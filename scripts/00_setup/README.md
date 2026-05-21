# 00_setup

Bootstrap step. After cloning, run:

```bash
conda env create -f ../../environment.yml
conda activate ckm-cross-national
pytest ../../tests/
```

`pytest` must be green before proceeding to acquisition (`01_*`, `02_*`).
