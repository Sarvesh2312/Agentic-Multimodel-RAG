from app.ingestion.tables import normalize_table, parse_number, row_lines

INCOME = [
    ["MICROSOFT CORPORATION", None, None, None, None],
    ["INCOME STATEMENTS", None, None, None, None],
    ["(In millions)", None, None, None, None],
    [None, "Three Months Ended", None, "Twelve Months Ended", None],
    [None, 2025, 2024, 2025, 2024],
    ["Revenue:", None, None, None, None],
    ["   Product", 17136, 13217, 63946, 64773],
    ["      Total revenue", 76441, 64727, 281724, 245122],
    ["Cost of revenue:", None, None, None, None],
    ["   Product", 3314, 1438, 13501, 15272],
    ["Research and development", 8829, 8056, 32488, 29510],
]


def test_parse_number_formats():
    assert parse_number("1,234") == 1234
    assert parse_number("(1,234)") == -1234
    assert parse_number("$ 12.5") == 12.5
    assert parse_number("12%") == 12
    assert parse_number(7) == 7
    for text in ["FY25", "", None, "1.2.3", True]:
        assert parse_number(text) is None


def test_financial_statement_headers_and_groups():
    table = normalize_table(INCOME)
    assert table.kind == "numeric"
    assert table.title == "MICROSOFT CORPORATION"
    assert table.notes == ["MICROSOFT CORPORATION", "INCOME STATEMENTS", "(In millions)"]
    assert table.columns == [
        "Three Months Ended 2025",
        "Three Months Ended 2024",
        "Twelve Months Ended 2025",
        "Twelve Months Ended 2024",
    ]
    labels = [row.label for row in table.rows]
    assert labels == [
        "Revenue > Product",
        "Revenue > Total revenue",
        "Cost of revenue > Product",
        "Research and development",
    ]
    assert table.rows[1].numbers[2] == 281724
    assert "Revenue > Total revenue: Three Months Ended 2025 = 76441" in row_lines(table)[1]


def test_symbol_and_empty_columns_are_dropped():
    grid = [
        ["", "2025", "", "2024"],
        ["Revenue", "$", "100", "$", "90"],
    ]
    grid[0] = ["", "", "2025", "", "2024"]
    table = normalize_table(grid)
    assert table.columns == ["2025", "2024"]
    assert table.rows[0].values == ["100", "90"]


def test_text_table_inherits_spanning_labels():
    grid = [
        ["Function", "Category"],
        ["Identify", "Asset Management"],
        ["", "Risk Assessment"],
    ]
    table = normalize_table(grid)
    assert table.kind == "text"
    assert [r.label for r in table.rows] == ["Identify", "Identify"]
    assert row_lines(table)[1] == "Function: Identify; Category: Risk Assessment"


def test_non_tables_return_none():
    assert normalize_table([["only one column"], ["x"]]) is None
    assert normalize_table([["a", "b"]]) is None


def test_label_whitespace_and_header_only_columns():
    grid = [
        [None, "June 30,\n2025", "June 30, 2024", "June 30, 2024"],
        ["Cash and\ncash equivalents", 30242, 18315, None],
    ]
    table = normalize_table(grid)
    assert table.columns == ["June 30, 2025", "June 30, 2024"]
    assert table.rows[0].label == "Cash and cash equivalents"
    assert table.rows[0].values == ["30242", "18315"]
