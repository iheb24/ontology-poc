"""LLM fact extraction: the model proposes, the ontology disposes.

The LLM returns structured JSON (entities + triples referring to entity
names). Resolution maps names to canonical entities, builds Triple objects
with chunk-level provenance, and lets Pydantic reject anything the
ALLOWED_TRIPLES whitelist forbids.
"""

from pydantic import BaseModel, ValidationError

from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.ingest.chunker import prefixed_text
from ontology.models import Chunk
from ontology.ontology import Entity, EntityType, Predicate, Provenance, Triple, resolve, slugify

EXTRACTION_SYSTEM = """You extract facts from engineering documents into a strict ontology.

Entity types: service, component, datastore, team, incident, decision.
Predicates: depends_on, owns, reads_from, writes_to, caused_by, mitigated_by, \
supersedes, affects.

Rules:
- Only extract facts explicitly stated in the text. Never invent entities or relations.
- Use the exact canonical names from the text (e.g. "Checkout", "ADR-001", "Session Cache").
- Keep entity names short and canonical (e.g. "Checkout", "ADR-001", "INC-001", "Payments"). \
Never use full sentences or incident headlines as entity names.
- Do not extract rejected alternatives, generic concepts, or unmentioned third-party tools.
- Teams own services, components and datastores.
- Services and components depend on services, components and datastores, and
  read from / write to datastores.
- Incidents are caused_by decisions or components, affect services, components
  or datastores, and are mitigated_by decisions.
- Decisions affect services, components or datastores, and supersede other decisions.
- If the text states no facts, return empty lists."""


class ExtractedEntity(BaseModel):
    type: EntityType
    name: str


class ExtractedTriple(BaseModel):
    """subject/object are names (or canonical ids) of entities from the same chunk."""

    subject: str
    predicate: Predicate
    object: str


class ExtractionResult(BaseModel):
    """The LLM's structured output for one chunk."""

    entities: list[ExtractedEntity] = []
    triples: list[ExtractedTriple] = []


class ExtractionOutcome(BaseModel):
    """Validated facts for one chunk: accepted triples, entity ids, rejects."""

    triples: list[Triple]
    entity_ids: list[str]
    rejected: int


def _canonicalize_entity(
    extracted: ExtractedEntity,
    *,
    use_curated_aliases: bool = True,
) -> Entity:
    """Resolve surface variants (e.g. "Checkout service", mis-typed "Pricing Engine")
    to canonical (type, slug) from ALIASES, preventing split graph nodes."""
    if use_curated_aliases:
        resolved = resolve(extracted.name)
        if resolved:
            resolved_type, resolved_slug = resolved[0].split(":", 1)
            return Entity(type=EntityType(resolved_type), name=extracted.name, slug=resolved_slug)
    return Entity(type=extracted.type, name=extracted.name)


def _lookup_entity(
    ref: str,
    entities: dict[str, Entity],
    *,
    use_curated_aliases: bool = True,
) -> Entity | None:
    """Match a triple endpoint against extracted chunk entities by name, slug,
    or alias-resolved canonical ID."""
    entity = entities.get(ref) or entities.get(slugify(ref))
    if entity is not None:
        return entity
    if use_curated_aliases:
        for cid in resolve(ref):
            if cid in entities:
                return entities[cid]
    return None


def resolve_extraction(
    result: ExtractionResult,
    chunk: Chunk,
    *,
    use_curated_aliases: bool = True,
) -> ExtractionOutcome:
    """Map the LLM's proposals onto canonical entities and validated triples."""
    entities: dict[str, Entity] = {}
    for extracted in result.entities:
        entity = _canonicalize_entity(extracted, use_curated_aliases=use_curated_aliases)
        entities[extracted.name] = entity
        raw_slug = slugify(extracted.name)
        if raw_slug:
            entities[raw_slug] = entity
        if entity.slug:
            entities[entity.slug] = entity
        entities[entity.id] = entity
    triples: list[Triple] = []
    rejected = 0
    for extracted in result.triples:
        subject = _lookup_entity(
            extracted.subject, entities, use_curated_aliases=use_curated_aliases
        )
        object_ = _lookup_entity(
            extracted.object, entities, use_curated_aliases=use_curated_aliases
        )
        if subject is None or object_ is None:
            rejected += 1
            continue
        try:
            triples.append(
                Triple(
                    subject=subject,
                    predicate=extracted.predicate,
                    object=object_,
                    provenance=Provenance(chunk_id=chunk.id, source_uri=chunk.source_uri),
                )
            )
        except ValidationError:
            rejected += 1
    unique_ids = sorted({entity.id for entity in entities.values()})
    return ExtractionOutcome(triples=triples, entity_ids=unique_ids, rejected=rejected)


class FactExtractor:
    """Runs the bounded-retry structured extraction against the LLM adapter."""

    def __init__(self, llm: OpenAICompatibleLLM, *, use_curated_aliases: bool = True) -> None:
        self._llm = llm
        self._use_curated_aliases = use_curated_aliases

    def extract_chunk(self, chunk: Chunk) -> ExtractionOutcome:
        result = self._llm.extract(
            system=EXTRACTION_SYSTEM,
            prompt=prefixed_text(chunk),
            response_model=ExtractionResult,
        )
        return resolve_extraction(
            result,
            chunk,
            use_curated_aliases=self._use_curated_aliases,
        )
