
import csv
import json
import re
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
import networkx as nx
# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {".csv", ".txt", ".tsv"}

# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def get_delimiter(file_path):
    with open(file_path, "r", encoding="utf-8-sig",
              errors="replace", newline="") as f:
        sample = f.read(8192)

    try:
        return csv.Sniffer().sniff(
            sample, delimiters=",\t;|"
        ).delimiter
    except csv.Error:
        return ","


def is_number(value):
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False


def clean_id(value):
    value = str(value).strip()

    # Normalise integer-like IDs without changing
    # genuine string identifiers.
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass

    return value


def inspect_file(file_path):
    delimiter = get_delimiter(file_path)

    with open(file_path, "r", encoding="utf-8-sig",
              errors="replace", newline="") as f:

        reader = csv.reader(f, delimiter=delimiter)

        first_row = next(reader, [])
        if not first_row:
            return None

        has_header = not is_number(first_row[0])

        if has_header:
            columns = [
                str(col).strip() or f"unnamed_{i}"
                for i, col in enumerate(first_row)
            ]
            first_data = next(reader, None)
        else:
            columns = [
                f"column_{i+1}"
                for i in range(len(first_row))
            ]
            first_data = first_row

        sample_rows = []
        if first_data is not None:
            sample_rows.append(first_data[:8])

        row_count = 0
        column_counts = Counter()
        class_counts = Counter()
        ids = set()
        edge_sources = set()
        edge_targets = set()

        def process_row(row):
            nonlocal row_count

            if not row or all(not x.strip() for x in row):
                return

            row_count += 1
            column_counts[len(row)] += 1

            stem = file_path.stem.lower()

            if "features_part" in stem:
                ids.add(clean_id(row[0]))

            elif "classes" in stem and len(row) >= 2:
                ids.add(clean_id(row[0]))
                class_counts[row[1].strip()] += 1

            elif "edgelist" in stem and len(row) >= 2:
                edge_sources.add(clean_id(row[0]))
                edge_targets.add(clean_id(row[1]))

        if first_data is not None:
            process_row(first_data)

        for row in reader:
            if len(sample_rows) < 3:
                sample_rows.append(row[:8])
            process_row(row)

    return {
        "name": file_path.name,
        "size_mb": round(file_path.stat().st_size / (1024 ** 2), 2),
        "header": has_header,
        "columns": columns,
        "column_count": len(columns),
        "rows": row_count,
        "column_widths": dict(column_counts),
        "sample": sample_rows,
        "ids": ids,
        "class_counts": class_counts,
        "edge_sources": edge_sources,
        "edge_targets": edge_targets
    }


# --------------------------------------------------
# 3. FIND AND INSPECT ALL DATA FILES
# --------------------------------------------------

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Data folder not found: {DATA_DIR}"
    )

files = sorted(
    f for f in DATA_DIR.iterdir()
    if f.is_file()
    and f.suffix.lower() in SUPPORTED_EXTENSIONS
)

print("\nTOTAL DATA FILES:", len(files))

results = []

for file in files:
    print("\nInspecting:", file.name)

    try:
        result = inspect_file(file)

        if result:
            results.append(result)

            print("Rows:", result["rows"])
            print("Columns:", result["column_count"])
            print("Size:", result["size_mb"], "MB")
            print("Header:", result["header"])
            print("Sample:", result["sample"][:2])

    except Exception as error:
        print("ERROR:", error)


# --------------------------------------------------
# 4. GENERATE FILE INVENTORY
# --------------------------------------------------

inventory_path = OUTPUT_DIR / "file_inventory.csv"

with open(inventory_path, "w", newline="",
          encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "File", "Size_MB", "Rows",
        "Columns", "Has_Header", "Column_Widths"
    ])

    for r in results:
        writer.writerow([
            r["name"],
            r["size_mb"],
            r["rows"],
            r["column_count"],
            r["header"],
            json.dumps(r["column_widths"])
        ])


# --------------------------------------------------
# 5. IDENTIFY DATASET COMPONENTS
# --------------------------------------------------

feature_files = [
    r for r in results
    if re.search(r"features_part\d+", r["name"], re.I)
]

class_files = [
    r for r in results
    if "classes" in r["name"].lower()
]

edge_files = [
    r for r in results
    if "edgelist" in r["name"].lower()
]

feature_ids = set()
class_ids = set()
edge_sources = set()
edge_targets = set()

class_counts = Counter()

for r in feature_files:
    feature_ids.update(r["ids"])

for r in class_files:
    class_ids.update(r["ids"])
    class_counts.update(r["class_counts"])

for r in edge_files:
    edge_sources.update(r["edge_sources"])
    edge_targets.update(r["edge_targets"])


# --------------------------------------------------
# 6. FEATURE STRUCTURE VALIDATION
# --------------------------------------------------

feature_widths = {
    r["column_count"] for r in feature_files
}

feature_headers = {
    tuple(r["columns"]) for r in feature_files
    if r["header"]
}

feature_rows = {
    r["rows"] for r in feature_files
}

feature_structure_consistent = (
    len(feature_widths) <= 1
    and len(feature_headers) <= 1
)

if feature_files and feature_structure_consistent:
    width = next(iter(feature_widths))

    if width == 167:
        feature_columns = (
            ["txId", "time_step"]
            + [f"feature_{i:03d}" for i in range(1, 166)]
        )
    elif feature_headers:
        feature_columns = list(next(iter(feature_headers)))
    else:
        feature_columns = [
            f"column_{i+1}" for i in range(width)
        ]
else:
    feature_columns = []


# --------------------------------------------------
# 7. GRAPH DATA VALIDATION
# --------------------------------------------------

missing_class_ids = feature_ids - class_ids
extra_class_ids = class_ids - feature_ids

known_transactions = feature_ids

missing_edge_sources = edge_sources - known_transactions
missing_edge_targets = edge_targets - known_transactions

# --------------------------------------------------
# 8. CREATE DATA DICTIONARY
# --------------------------------------------------

data_dictionary = []

data_dictionary.append(
    "PROPOSED PROPERTY GRAPH DATA DICTIONARY\n"
)

data_dictionary.append(
    "\n1. NODE: Transaction\n"
)

data_dictionary.append(
    "Unique key: txId\n"
)

data_dictionary.append(
    "Properties:\n"
    "- txId: Unique transaction identifier\n"
    "- time_step: Transaction time period\n"
    "- class: Transaction label (1, 2, unknown)\n"
    "- feature_001 onwards: Numerical transaction features\n"
)

data_dictionary.append(
    "\n2. RELATIONSHIP: TRANSFER\n"
)

data_dictionary.append(
    "Direction: Source Transaction -> Target Transaction\n"
)

data_dictionary.append(
    "Properties:\n"
    "- source_txId: Source transaction identifier\n"
    "- target_txId: Target transaction identifier\n"
)

data_dictionary.append(
    "\n3. DATASET MAPPING\n"
)

data_dictionary.append(
    "- features_part files: Transaction node properties\n"
    "- elliptic_txs_classes: Transaction class labels\n"
    "- elliptic_txs_edgelist: Transaction relationships\n"
)

if feature_widths == {167}:
    data_dictionary.append(
        "\nFeature structure detected: 167 columns "
        "(txId + time_step + 165 features).\n"
    )
else:
    data_dictionary.append(
        "\nWARNING: Feature structure requires manual "
        "verification before assigning final column names.\n"
    )

if not feature_structure_consistent:
    data_dictionary.append(
        "WARNING: Feature parts have inconsistent structures.\n"
    )

data_dictionary.append(
    "\n4. VALIDATION RESULTS\n"
)

data_dictionary.append(
    f"Unique feature transaction IDs: {len(feature_ids)}\n"
)

data_dictionary.append(
    f"Unique class transaction IDs: {len(class_ids)}\n"
)

data_dictionary.append(
    f"Unique edge source IDs: {len(edge_sources)}\n"
)

data_dictionary.append(
    f"Unique edge target IDs: {len(edge_targets)}\n"
)

data_dictionary.append(
    f"Feature IDs without class records: {len(missing_class_ids)}\n"
)

data_dictionary.append(
    f"Class IDs without feature records: {len(extra_class_ids)}\n"
)

data_dictionary.append(
    f"Edge sources missing from feature files: "
    f"{len(missing_edge_sources)}\n"
)

data_dictionary.append(
    f"Edge targets missing from feature files: "
    f"{len(missing_edge_targets)}\n"
)

data_dictionary.append(
    f"Class distribution: {dict(class_counts)}\n"
)

with open(
    OUTPUT_DIR / "data_dictionary.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("".join(data_dictionary))


# --------------------------------------------------
# 9. CREATE GRAPH ARCHITECTURE DIAGRAM
# --------------------------------------------------

diagram = """
flowchart LR
    A["Transaction Features"] --> B["Transaction Node"]
    C["Transaction Classes"] --> B
    B --> D["Transaction Properties"]
    E["Transaction Edge List"] --> F["TRANSFER Relationship"]
    B --> F
    F --> B
"""

with open(
    OUTPUT_DIR / "graph_schema.mmd",
    "w",
    encoding="utf-8"
) as f:
    f.write(diagram)


# --------------------------------------------------
# 10. GENERATE COMPLETE INSPECTION REPORT
# --------------------------------------------------

report = []

report.append("# DATASET INSPECTION REPORT\n\n")

report.append(f"Files inspected: {len(results)}\n\n")

report.append("## File Details\n\n")

for r in results:
    report.append(f"### {r['name']}\n")
    report.append(f"- Rows: {r['rows']}\n")
    report.append(f"- Columns: {r['column_count']}\n")
    report.append(f"- Size: {r['size_mb']} MB\n")
    report.append(f"- Header present: {r['header']}\n")
    report.append(
        f"- Sample records: {r['sample']}\n\n"
    )

report.append("## Feature Structure\n\n")
report.append(
    f"- Number of feature files: {len(feature_files)}\n"
)
report.append(
    f"- Column counts: {sorted(feature_widths)}\n"
)
report.append(
    f"- Consistent structure: {feature_structure_consistent}\n"
)
report.append(
    f"- Distinct row counts among parts: {sorted(feature_rows)}\n\n"
)

report.append("## Class Distribution\n\n")
report.append(f"{dict(class_counts)}\n\n")

report.append("## Graph Validation\n\n")
report.append(f"- Unique feature IDs: {len(feature_ids)}\n")
report.append(f"- Unique class IDs: {len(class_ids)}\n")
report.append(
    f"- Missing class records: {len(missing_class_ids)}\n"
)
report.append(
    f"- Extra class records: {len(extra_class_ids)}\n"
)
report.append(
    f"- Missing edge sources: {len(missing_edge_sources)}\n"
)
report.append(
    f"- Missing edge targets: {len(missing_edge_targets)}\n"
)

with open(
    OUTPUT_DIR / "inspection_report.md",
    "w",
    encoding="utf-8"
) as f:
    f.write("".join(report))


# --------------------------------------------------
# 11. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("DATASET INSPECTION COMPLETED")
print("=" * 55)

print("Files inspected:", len(results))
print("Feature files:", len(feature_files))
print("Unique transaction IDs:", len(feature_ids))
print("Unique class IDs:", len(class_ids))
print("Class distribution:", dict(class_counts))
print("Consistent feature structure:",
      feature_structure_consistent)

print("\nOUTPUT FILES:")

for file in OUTPUT_DIR.iterdir():
    print("-", file.name)

print("\nReview the reports before finalising your graph model.")


def generate_graph_image():

    G = nx.DiGraph()

    # Find the actual edge file
    edge_file = next(
        DATA_DIR.glob("*edgelist*"),
        None
    )

    if edge_file is None:
        print("Edge list file not found!")
        return

    # Read actual transaction relationships
    import csv

    with open(edge_file, "r", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            if len(row) < 2:
                continue

            source = row[0].strip()
            target = row[1].strip()

            # Ignore headers or invalid rows
            if not source.isdigit() or not target.isdigit():
                continue

            G.add_edge(source, target)

            # Limit visualization to a readable connected sample
            if G.number_of_nodes() >= 30 and G.number_of_edges() >= 30:
                break

    if G.number_of_edges() == 0:
        print("No valid transaction relationships found!")
        return

    # Draw graph
    plt.figure(figsize=(16, 11))

    pos = nx.spring_layout(G, seed=42, k=0.8)

    nx.draw_networkx_nodes(
        G, pos,
        node_size=750,
        node_color="#4A90E2",
        edgecolors="black",
        linewidths=1
    )

    nx.draw_networkx_edges(
        G, pos,
        edge_color="#16A34A",
        width=1.8,
        arrows=True,
        arrowsize=20,
        connectionstyle="arc3,rad=0.08"
    )

    nx.draw_networkx_labels(
        G, pos,
        font_size=8,
        font_weight="bold"
    )

    plt.title(
        "Elliptic Dataset - Transaction Relationship Graph",
        fontsize=16,
        fontweight="bold"
    )

    plt.axis("off")
    plt.tight_layout()

    # Save graph image
    graph_path = OUTPUT_DIR / "transaction_relationship_graph.png"

    plt.savefig(
        graph_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graph saved:", graph_path)
    print("Total nodes displayed:", G.number_of_nodes())
    print("Total relationships displayed:", G.number_of_edges())


generate_graph_image()
