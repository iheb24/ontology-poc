"""Custom exceptions for ontology."""


class OntologyError(Exception):
    """Base class for all ontology errors."""


class OntologyViolation(OntologyError, ValueError):
    """A triple violates the ALLOWED_TRIPLES whitelist.

    Subclasses ValueError so Pydantic wraps it into ValidationError when
    raised from a model validator.
    """


class ExtractionError(OntologyError):
    """LLM structured extraction failed after the bounded retries."""


class AdapterError(OntologyError):
    """An external store or model adapter call failed."""


class IngestError(OntologyError):
    """A document could not be loaded or converted for ingestion."""
