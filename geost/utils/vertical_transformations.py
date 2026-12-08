from geost.data import nllat


class LazyCachedDict(dict):
    def __getitem__(self, key):
        value = super().__getitem__(key)

        if callable(value):
            result = value()
            self[key] = result
            return result

        return value


VERTICAL_DATUM_CONVERSIONS = LazyCachedDict(
    {
        # From NAP to others
        "EPSG:5709>EPSG:5714": 0,
        "EPSG:5709>EPSG:5710": 2.33,
        "EPSG:5709>EPSG:5861": lambda: nllat() * 0.01,
        # From TAW to others
        "EPSG:5710>EPSG:5709": -2.33,
        "EPSG:5710>EPSG:5714": -2.33,
        "EPSG:5710>EPSG:5861": lambda: nllat() * 0.01 - 2.33,
        # From MSL to others
        "EPSG:5714>EPSG:5709": 0,
        "EPSG:5714>EPSG:5710": 2.33,
        "EPSG:5714>EPSG:5861": lambda: nllat() * 0.01,
        # From LAT to others
        "EPSG:5861>EPSG:5714": lambda: nllat() * -0.01,
        "EPSG:5861>EPSG:5709": lambda: nllat() * -0.01,
        "EPSG:5861>EPSG:5710": lambda: nllat() * -0.01 + 2.33,
    }
)
