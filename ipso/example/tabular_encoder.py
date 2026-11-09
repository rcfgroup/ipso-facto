"""TabularEncoder — the input encoder this package ships.

EASUL 1.0.2 gives its algorithms an ``encoder`` and calls ``encoder.encode_dataset``
while preparing input, but ships no implementation (only an ``InputEncoder`` base
that lacks that method). Rather than extend EASUL, the package carries the encoder
its model was trained with, so the model runs exactly as it was built.

Ported from the legacy IPSO work (`easul/algorithm/encoding.py`, an "EASUL v2
addition"):

* continuous — z-score normalisation, ``(value - mean) / std`` (the legacy
  extraction this model came with spells this type ``normalise``; both are accepted)
* categorical — target encoding through a probability table
* binary — pass-through

The encoding tables are JSON, so the package records them declaratively; this module
is what makes them executable.
"""

import logging

LOG = logging.getLogger(__name__)


class TabularEncoder:
    """Encode tabular clinical data for a fitted model.

    Args:
        encodings: Mapping of field name to specification —
            ``{"type": "continuous", "mean": float, "std": float}``,
            ``{"type": "categorical", "table": {category: float}}`` or
            ``{"type": "binary"}``.
    """

    def __init__(self, encodings: dict):
        self.encodings = encodings

    def encode_field(self, field: str, value) -> float:
        spec = self.encodings[field]  # raises KeyError for unknown fields
        encoding_type = spec["type"]

        if encoding_type in ("continuous", "normalise"):
            return _zscore(value, spec["mean"], spec["std"])

        if encoding_type == "categorical":
            return _categorical_lookup(value, spec["table"])

        if encoding_type == "binary":
            return value

        raise ValueError(f"Unknown encoding type '{encoding_type}' for field '{field}'")

    def encode(self, data: dict) -> dict:
        return {field: self.encode_field(field, value) for field, value in data.items()}

    def is_field_encoded(self, field_name: str) -> bool:
        """EASUL interface: True if this encoder encodes ``field_name``."""
        return field_name in self.encodings

    def encode_dataset(self, dinput) -> None:
        """EASUL interface: encode every known field of ``dinput`` in place.

        Fields absent from the data are left alone; ``dinput.encoded_with`` is set so
        EASUL can tell the dataset was encoded by this encoder.
        """
        for field_name in self.encodings:
            if field_name in dinput.data.columns:
                dinput.data[field_name] = dinput.data[field_name].apply(
                    lambda value, field=field_name: self.encode_field(field, value)
                )
                LOG.debug("Encoded field '%s'", field_name)
        dinput.encoded_with = self


def _zscore(value: float, mean: float, std: float) -> float:
    return (value - mean) / std


def _categorical_lookup(value, table: dict) -> float:
    # pandas may represent integer categories as floats (e.g. 0.0 for category 0)
    if isinstance(value, float) and value.is_integer():
        key = str(int(value))
    else:
        key = str(value)
    if key not in table:
        raise KeyError(f"Category '{value}' not found in encoding table. "
                       f"Known categories: {list(table)}")
    return table[key]
