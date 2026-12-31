"""Mermaid diagrams of how each modelling approach reaches an answer."""

import pandas as pd

LINEAR = """flowchart LR
    a["Usual move"] -->|"x weight"| s(("Add up"))
    b["Days to report"] -->|"x weight"| s
    s --> c["Squeeze to 0-100%"]
    c --> p(["Chance"])
"""
BOOSTED = """flowchart TB
    t1["Tree 1: a rough guess"] -->|"what it got wrong"| t2["Tree 2: a small fix"]
    t2 -.->|"and so on"| tn["Tree 150: a tiny fix"]
    tn --> p(["Chance = all of them added up"])
"""
FOREST = """flowchart LR
    d["The same stocks"] -->|"random sample"| t1["Tree 1"]
    d -->|"random sample"| t2["Tree 2"]
    d -->|"random sample"| t3["Tree 200"]
    t1 --> v(("Average"))
    t2 --> v
    t3 --> v
    v --> p(["Chance"])
"""
NETWORK = """flowchart LR
    a["Usual move"] --> h1(("1")) & h2(("2")) & h3(("...32"))
    b["Days to report"] --> h1 & h2 & h3
    h1 --> k1(("1")) & k2(("...16"))
    h2 --> k1 & k2
    h3 --> k1 & k2
    k1 --> p(["Chance"])
    k2 --> p
"""
BLEND = """flowchart LR
    s["One stock"] --> a["Boosted trees"] & b["Random forest"] & c["Neural network"]
    a --> v(("Average"))
    b --> v
    c --> v
    v --> p(["One answer"])
"""


def _question(node: pd.Series) -> str:
    if node["input"] == "days":
        return f"Report within {int(node['limit'])} days?"
    return f"Usual move in the<br>lowest {node['limit']:.0f}% of stocks?"


def tree(nodes: pd.DataFrame) -> str:
    """A fitted tree from teaching.Lesson.small_tree: questions in boxes, answers at the ends."""
    lines = ["flowchart TD"]
    for name, node in nodes.iterrows():
        if pd.isna(node["input"]):
            lines.append(f'    n{name}(["{node["chance"]:.0%} chance"])')
        else:
            lines.append(f'    n{name}["{_question(node)}"]')
            lines.append(f"    n{name} -->|yes| n{node['yes']}")
            lines.append(f"    n{name} -->|no| n{node['no']}")
    return "\n".join(lines)
