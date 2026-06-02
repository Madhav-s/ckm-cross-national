"""Harmonized column aliases for v6.1 feature availability audit."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnSpec:
    spec_name: str
    v6_column: str
    notes: str = ""


# Spec name -> v6 processed parquet column (read-only from forward_v6)
AUDIT_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("waist_cm", "waist"),
    ColumnSpec("systolic_bp", "sbp_mean"),
    ColumnSpec("diastolic_bp", "dbp_mean"),
    ColumnSpec("hdl_cholesterol", "hdl"),
    ColumnSpec("triglycerides", "triglycerides"),
    ColumnSpec("total_cholesterol", "total_cholesterol"),
    ColumnSpec("fasting_glucose", "fasting_glucose"),
    ColumnSpec("sex", "sex"),
    ColumnSpec("antihypertensive", "on_antihypertensive", "prefer over on_ras_blocker (39% NHANES miss)"),
    ColumnSpec("education", "education_2level", "already harmonized in Set B"),
    ColumnSpec("income_pir", "indfmpir"),
    ColumnSpec("income_quintile", "income_quintile_harmonized"),
    ColumnSpec("food_security", "", "absent in processed export"),
)

CORE_GATE_VARS = (
    "waist_cm",
    "systolic_bp",
    "diastolic_bp",
    "hdl_cholesterol",
    "total_cholesterol",
    "sex",
    "antihypertensive",
)

# NHANES fasting subsample: TG/FG ~50% missing — documented exception
FASTING_EXCEPTION_VARS = ("triglycerides", "fasting_glucose")
