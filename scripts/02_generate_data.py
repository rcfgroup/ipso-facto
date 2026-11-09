"""Generate the `synthetic.csv` data file in `scripts/data`

    uv run python scripts/02_generate_data.py

Uses HeadFake to produce plausible clinical data based on statistical distributions.
Re-running this will regenerate the data. If the seed is changed it will change the data and the
evidence pipeline will need to be re-run.
"""

import headfake as hf
import scipy.stats
from headfake.field import OptionValueField, NumberField

from ipso.example import REPOSITORY_PATH

gen = hf.HeadFake.from_python(
    {"fieldset":
    hf.Fieldset(
        fields = {
            "age":hf.field.NumberField(distribution=scipy.stats.norm, sd=5, mean=62, dp=0),
            "confusion":hf.field.OptionValueField(probabilities={0:0.9, 1:0.1}),
            "urea":hf.field.NumberField(distribution=scipy.stats.norm,sd=5, mean=15,dp=2),
            "rr": hf.field.NumberField(distribution=scipy.stats.norm,sd=5, mean=15, dp=2),
            "sbp": hf.field.NumberField(distribution=scipy.stats.norm, sd=5, mean=120, dp=2),
            "dbp": hf.field.NumberField(distribution=scipy.stats.norm, sd=5, mean=80, dp=2),
            "temperature":hf.field.NumberField(distribution=scipy.stats.norm, sd=0.3, mean=37, dp=2),
            "o2_saturation":hf.field.NumberField(distribution=scipy.stats.norm, sd=5, mean=97, dp=1),
            "crea": hf.field.NumberField(distribution=scipy.stats.norm, sd=10, mean=120, dp=1),
            "k": hf.field.NumberField(distribution=scipy.stats.norm, sd=0.5, mean=4, dp=1),
            "gfr": hf.field.NumberField(distribution=scipy.stats.norm, sd=1, mean=64, dp=1),
            "sex": hf.field.GenderField(male_probability=0.5, male_value=1, female_value=0),
            "ethnicity":hf.field.OptionValueField(probabilities={
                "0": 0.80,
                "3": 0.02,
                "6": 0.02,
                "12": 0.02,
                "7": 0.01,
                "8": 0.02,
                "1": 0.05,
                "10": 0.02,
                "9": 0.01,
                "2": 0.01,
                "13": 0.01,
                "14": 0.01,
                "15": 0.0,
                "16": 0.0,
                "11": 0.0,
                "4": 0.0
              }),
            "comorb_score":hf.field.NumberField(distribution=scipy.stats.norm, sd=1, mean=5, dp=1),
            "spcfc_comorb":hf.field.OptionValueField(probabilities={0:0.99, 1:0.01}),
            "had_prev_admin":hf.field.OptionValueField(probabilities={0:0.9, 1:0.1}),
        }
    )
    }
)

if __name__ == "__main__":
    gen.set_seed(1234)
    print(gen.generate(1000).to_csv(REPOSITORY_PATH / f"scripts/data/synthetic.csv", index=False))