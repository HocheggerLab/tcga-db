"""Tests for the db sources accepted by :mod:`tcga_db.plots.data`."""

from collections.abc import Generator
from pathlib import Path

import duckdb
import pytest

from tcga_db.plots.data import (
    Remote,
    _bind,
    get_gene_expression,
    get_survival_data,
    get_tissue_mapping,
    resolve_gene,
)

GENE = "ENSG00000120539"


def _create_tables(con: duckdb.DuckDBPyConnection, schema: str = "") -> None:
    """Create a minimal tcga schema: two BRCA tumours, one GTEx breast normal."""
    p = f"{schema}." if schema else ""
    con.execute(f"""
        CREATE TABLE {p}genes AS SELECT * FROM (VALUES
            ('{GENE}', 'MASTL', TRUE)) t(gene_id, gene_symbol, is_protein_coding);
        CREATE TABLE {p}samples AS SELECT * FROM (VALUES
            ('T1', 'P1', 'TCGA', 'Breast Invasive Carcinoma', 'breast', TRUE, '01'),
            ('T2', 'P2', 'TCGA', 'Breast Invasive Carcinoma', 'breast', TRUE, '01'),
            ('N1', 'G1', 'GTEx', 'Breast', 'breast', FALSE, NULL))
            t(sample_id, patient_id, source_study, detailed_category,
              primary_site_normalised, is_tumour, sample_type_code);
        CREATE TABLE {p}expression_tpm_wide AS SELECT * FROM (VALUES
            ('T1', 3.0::FLOAT), ('T2', 5.0::FLOAT), ('N1', 1.0::FLOAT)) t(sample_id, "{GENE}");
        CREATE TABLE {p}tissue_mapping AS SELECT * FROM (VALUES
            ('BRCA', 'Breast', 'breast', 'Breast')) t(tcga_cancer_type,
            gtex_tissue, primary_site_normalised, description);
        CREATE TABLE {p}survival AS SELECT * FROM (VALUES
            ('P1', 100, TRUE), ('P2', 200, FALSE)) t(patient_id, os_time, os_event);
    """)


@pytest.fixture
def db_file(tmp_path: Path) -> Path:
    """A tcga.duckdb file holding the minimal schema."""
    path = tmp_path / "tcga.duckdb"
    with duckdb.connect(str(path)) as con:
        _create_tables(con)
    return path


@pytest.fixture
def remote() -> Generator[Remote]:
    """A connection with the schema under an attached catalog, as over Quack."""
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS lab")
    con.execute("CREATE SCHEMA lab.tcga")
    _create_tables(con, "lab.tcga")
    yield Remote(con, "lab.tcga")
    con.close()


def test_sources_agree(db_file: Path, remote: Remote) -> None:
    """A path, a plain connection and a Remote return the same data."""
    with duckdb.connect(str(db_file), read_only=True) as plain:
        for source in (db_file, str(db_file), plain, remote):
            assert resolve_gene("MASTL", source) == (GENE, "MASTL")
            expr = get_gene_expression(GENE, source, cancer_types=["BRCA"])
            assert sorted(expr["sample_id"]) == ["N1", "T1", "T2"]
            surv = get_survival_data(GENE, source)
            assert sorted(surv["patient_id"]) == ["P1", "P2"]
            assert len(get_tissue_mapping(source)) == 1


def test_connections_left_open(db_file: Path, remote: Remote) -> None:
    """Connections passed in are not closed by the query functions."""
    with duckdb.connect(str(db_file), read_only=True) as plain:
        resolve_gene("MASTL", plain)
        assert plain.execute("SELECT 1").fetchall() == [(1,)]
    resolve_gene("MASTL", remote)
    assert remote.con.execute("SELECT 1").fetchall() == [(1,)]


def test_missing_gene(remote: Remote) -> None:
    """Unknown genes raise the documented errors."""
    with pytest.raises(ValueError, match="not found"):
        resolve_gene("NOPE", remote)
    with pytest.raises(KeyError, match="ENSG_NOPE"):
        get_gene_expression("ENSG_NOPE", remote)


def test_bind_inlines_escaped_literals_for_remote(remote: Remote) -> None:
    """Remote params become literals; quotes are escaped, not injected."""
    sql, params = _bind(remote, "SELECT ? AS a, ? AS b", ["O'Brien", "x"])
    assert params is None
    assert sql == "SELECT 'O''Brien' AS a, 'x' AS b"
    assert remote.con.execute(sql).fetchall() == [("O'Brien", "x")]


def test_bind_leaves_local_queries_alone(db_file: Path) -> None:
    """Local sources keep real bound parameters."""
    assert _bind(db_file, "SELECT ?", ["a"]) == ("SELECT ?", ["a"])


def test_bind_placeholder_mismatch(remote: Remote) -> None:
    """A placeholder/value count mismatch is an error, not a silent shift."""
    with pytest.raises(ValueError, match="placeholders"):
        _bind(remote, "SELECT ?, ?", ["a"])
