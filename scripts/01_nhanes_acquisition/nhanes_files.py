"""Manifest of NHANES 2017-March 2020 (P_ pre-pandemic cycle) data files
needed for the CKM pipeline.

URL convention:
    https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/<NAME>.XPT
The server returns gzip-compressed bytes with a Content-Encoding: gzip header,
which `requests` decompresses transparently when reading `.content`.

Each entry lists the variables this pipeline expects from that file. If any
expected variable is absent from the actual SAS XPT, it is logged to
`outputs/codebook_comparison/missing_variables.csv` and processing continues.
"""

NHANES_BASE_URL = (
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"
)


NHANES_FILES = {
    "P_DEMO": [
        "SEQN",
        "RIDAGEYR",
        "RIAGENDR",
        "RIDRETH3",
        "RIDEXPRG",
        "DMDEDUC2",
        "INDFMPIR",
        "WTMECPRP",
        "WTINTPRP",
        "SDMVSTRA",
        "SDMVPSU",
    ],
    "P_BMX": [
        "SEQN",
        "BMXBMI",
        "BMXWAIST",
        "BMXHT",
    ],
    # 2017-March 2020 uses oscillometric BP (BPXO*); auscultatory BPX* is absent.
    "P_BPXO": [
        "SEQN",
        "BPXOSY1", "BPXOSY2", "BPXOSY3",
        "BPXODI1", "BPXODI2", "BPXODI3",
    ],
    "P_BPQ": [
        "SEQN",
        "BPQ020",   # ever told had hypertension
        "BPQ050A",  # currently taking antihypertensive
        "BPQ080",   # doctor told you had high cholesterol
        "BPQ090D",  # ever told to take cholesterol-lowering med
        "BPQ100D",  # now taking cholesterol-lowering med
    ],
    "P_MCQ": [
        "SEQN",
        "MCQ160B",  # congestive heart failure
        "MCQ160C",  # coronary heart disease
        "MCQ160D",  # angina
        "MCQ160E",  # heart attack
        "MCQ160F",  # stroke
    ],
    "P_KIQ_U": [
        "SEQN",
        "KIQ022",   # weak/failing kidneys
        "KIQ025",   # received dialysis in past 12 months
    ],
    "P_DIQ": [
        "SEQN",
        "DIQ010",   # ever told you had diabetes
        "DIQ050",   # taking insulin
        "DIQ070",   # taking diabetic pills to lower blood sugar
    ],
    "P_SMQ": [
        "SEQN",
        "SMQ020",   # smoked at least 100 cigarettes in life
        "SMQ040",   # do you now smoke cigarettes (1/2 = current)
    ],
    "P_ALQ": [
        "SEQN",
        "ALQ121",   # past 12mo, how often drink any alcohol
        "ALQ130",   # avg # alcoholic drinks/day past 12 months
    ],
    "P_PAQ": [
        "SEQN",
        "PAQ605", "PAQ610", "PAD615",  # vigorous work (yes/no, days/wk, min/day)
        "PAQ620", "PAQ625", "PAD630",  # moderate work
        "PAQ650", "PAQ655", "PAD660",  # vigorous recreation
        "PAQ665", "PAQ670", "PAD675",  # moderate recreation
    ],
    "P_TCHOL": [
        "SEQN",
        "LBXTC",
    ],
    "P_HDL": [
        "SEQN",
        "LBDHDD",
    ],
    "P_TRIGLY": [
        "SEQN",
        "LBXTR",
        "LBDLDL",   # NHANES-computed Friedewald (kept for QA only)
        "WTSAFPRP", # fasting subsample weight (pre-pandemic)
    ],
    "P_GLU": [
        "SEQN",
        "LBXGLU",
        "WTSAFPRP",
    ],
    "P_FASTQX": [
        "SEQN",
        "PHAFSTHR",  # fasting hours
        "PHAFSTMN",  # fasting minutes
        "PHDSESN",   # session in which SP was examined
    ],
    "P_GHB": [
        "SEQN",
        "LBXGH",
    ],
    "P_BIOPRO": [
        "SEQN",
        "LBXSCR",   # serum creatinine
        "LBXSBU",   # BUN
        "LBXSATSI", # ALT
        "LBXSASSI", # AST
        "LBXSAPSI", # ALP
        "LBXSGTSI", # GGT
        "LBXSTB",   # total bilirubin
        "LBXSAL",   # serum albumin
        "LBXSTP",   # total protein
        "LBXSNASI", # sodium
        "LBXSKSI",  # potassium
        "LBXSCA",   # calcium
        "LBXSPH",   # phosphate
    ],
    "P_CBC": [
        "SEQN",
        "LBXHGB",
        "LBXHCT",
        "LBXRBCSI",
        "LBXWBCSI",
        "LBXPLTSI",
        "LBXNEPCT",
        "LBXLYPCT",
    ],
    "P_ALB_CR": [
        "SEQN",
        "URXUMA",   # urine albumin
        "URXUCR",   # urine creatinine
    ],
    "P_HSCRP": [
        "SEQN",
        "LBXHSCRP",
    ],
    "P_INS": [
        "SEQN",
        "LBXIN",
        "WTSAFPRP",
    ],
    "P_RXQ_RX": [
        "SEQN",
        "RXDUSE",
        "RXDDRUG",
        "RXDDRGID",
    ],
    "P_LUX": [
        "SEQN",
        "LUXCAPM",
        "LUXKAPM",
    ],
}


# Optional v2 files — harmonization proceeds if absent (logged to missing_variables.csv).
OPTIONAL_V2_FILES = frozenset({"P_HSCRP", "P_INS", "P_RXQ_RX", "P_LUX"})


def file_url(name: str) -> str:
    """Full HTTPS URL for an NHANES P_ data file."""
    return f"{NHANES_BASE_URL}/{name}.XPT"
