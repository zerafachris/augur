import os
import pytest
import pandas as pd

from augur.curate.apply_geolocation_rules import (
    get_annotated_geolocation,
    load_geolocation_rules,
)


def test_case_sensitive_matching(tmp_path):
    """
    Regression test for #2083: `--case-sensitive` must match using the exact
    casing of the rules, not the inverted behaviour where an upper-cased rule
    silently stopped matching while a lower-cased rule matched everything.
    """
    rules_file = tmp_path / "rules.tsv"
    rules_file.write_text(
        "North America/USA/California/*\tNorth America/USA/California/Los Angeles\n"
    )

    # Case-sensitive: an exact-case rule must match an exact-case input.
    rules_cs = load_geolocation_rules(str(rules_file), case_sensitive=True)
    assert (
        get_annotated_geolocation(
            rules_cs,
            ["North America", "USA", "California", "Los Angeles"],
            case_sensitive=True,
        )
        == ("North America", "USA", "California", "Los Angeles")
    )
    # Case-sensitive: a mismatched-case input must NOT match.
    assert (
        get_annotated_geolocation(
            rules_cs,
            ["North America", "USA", "california", "Los Angeles"],
            case_sensitive=True,
        )
        is None
    )

    # Case-insensitive: mismatched-case input still matches (unchanged behaviour).
    rules_ci = load_geolocation_rules(str(rules_file), case_sensitive=False)
    assert (
        get_annotated_geolocation(
            rules_ci,
            ["North America", "USA", "california", "Los Angeles"],
            case_sensitive=False,
        )
        == ("North America", "USA", "California", "Los Angeles")
    )


@pytest.fixture
def geolocation_rules():
    """
    Returns the geolocation rules as a Pandas DataFrame
    """
    geolocation_rules_file = "augur/data/geolocation_rules.tsv"
    return pd.read_csv(
        geolocation_rules_file,
        sep="\t",
        names=['raw', 'annotations'],
        comment='#')


def test_geolocation_rules_are_not_duplicated(geolocation_rules):
    """
    Check for duplicated raw values.
    We want to avoid overwriting rules within our own rules.
    """
    duplicate_rule = geolocation_rules.loc[geolocation_rules.raw.duplicated()]
    assert len(duplicate_rule) == 0


def test_geolocation_rules_are_changing_values(geolocation_rules):
    """
    Check for rules where the raw values and annotations are the same.
    These rules are unnecessary as the values will be unchanged.
    """
    unchanged_rule = geolocation_rules.loc[geolocation_rules.raw == geolocation_rules.annotations]
    assert len(unchanged_rule) == 0


def test_geolocation_rules_are_not_cyclic(geolocation_rules):
    """
    Check for rules where the annotations exist in the raw values and
    the raw values exist in the annotations since this is the simplest
    way to flag cyclic rules.

    It won't catch all cyclic rules because wildcards might mask them,
    but it's better than nothing!
    """
    # Filter rules to ones that are changing values to make sure the same rules
    # don't get flagged by this test and `test_geolocation_rules_are_changing_values`
    changed_rules = geolocation_rules.loc[geolocation_rules.raw != geolocation_rules.annotations]
    cyclic_rules = changed_rules.loc[
        changed_rules.annotations.isin(changed_rules.raw) &
        changed_rules.raw.isin(changed_rules.annotations)
    ]
    assert len(cyclic_rules) == 0
