"""
Phase 3, Stage 3: a picture of the graph (Obsidian-style, in the browser).

This file turns a graph (from graph_builder.py, labelled or not) into ONE HTML
page. Open the page in any browser to see the graph move and settle, like
Obsidian's graph view. No model calls, and no new Python library: the drawing
library (vis-network) is loaded by the browser from the internet.

What the page shows:
    - every thing (node) as a dot; a dot with more links is bigger
    - the dot's colour shows what kind of thing it is (legend at the top):
        person      - someone who speaks in the chat (Melanie, Caroline)
        fact, preference, project, setup - for every other thing, the most
                      common type among the notes that mention it
    - every link as a line; a stronger link (higher weight) is thicker
    - a link whose notes are ALL OLD is dashed
    - the relation label on each link, with an arrow (Melanie -> owns -> Max),
      if relation_labeler.py has labelled the graph
What you can do on the page:
    - drag dots, zoom with the mouse wheel, move the whole picture
    - hover over a dot: only it and its neighbours stay bright
    - click a dot: a side panel lists every note that mentions it
      (turn, date, current or OLD)
    - type a name in the search box and press Enter to jump to it
    - turn the link labels on or off
    - move the "Spacing" slider to spread the dots further apart (fewer overlaps)

Example:
    graph with Melanie -- Max (label "owns", weight 1.72)
    -> results/graph/picture_sample_shared_mentions.html
       shows two dots joined by a thick line with an arrow and the word "owns"

How to use it:

    from graph.graph_picture import GraphPicture

    graph_picture = GraphPicture(verbose=True)
    graph_picture.make_picture(graph, "results/graph/picture_sample.html", title="Sample chat")

Public functions (call these from other files):
    make_picture(graph, picture_path, title)

Private functions (start with "_"): small steps used inside the class. They can
still be called directly from graph/test.py to test one step at a time.

With verbose=True, every function prints what it received and what it returned.
"""

import json
from pathlib import Path

from tqdm import tqdm

import config


# ------------------------------------------------------------------
# The HTML page
# ------------------------------------------------------------------
# Python fills in the four placeholders written like __THIS__:
#     __TITLE__           the page title
#     __NODES_JSON__      the dots, as JSON
#     __LINKS_JSON__      the lines, as JSON
#     __NOTES_JSON__      the notes of every dot, as JSON (for the side panel)
#     __SUMMARY__         a short line such as "12 things, 15 links"
# Plain text replacement is used (not .format), because the page itself is full
# of { and } characters.
PICTURE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  body { margin: 0; background: #1e1e1e; color: #dcddde; font-family: -apple-system, "Segoe UI", Ubuntu, sans-serif; }
  #top_bar { padding: 10px 16px; border-bottom: 1px solid #333; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
  #top_bar h1 { font-size: 16px; font-weight: 500; margin: 0; }
  #top_bar .muted { color: #8a8a8a; font-size: 13px; }
  #top_bar input[type=text] { background: #2a2a2a; color: #dcddde; border: 1px solid #444; border-radius: 6px; padding: 5px 8px; }
  #main { display: flex; height: calc(100vh - 52px); }
  #graph_area { flex: 1; }
  #side_panel { width: 340px; border-left: 1px solid #333; padding: 14px 16px; overflow-y: auto; font-size: 13px; }
  #side_panel h2 { font-size: 15px; font-weight: 500; margin: 0 0 4px 0; }
  .note { border-top: 1px solid #333; padding: 8px 0; line-height: 1.45; }
  .note .when { color: #8a8a8a; font-size: 12px; }
  .note.old { color: #8a8a8a; }
  .legend_item { margin-right: 10px; white-space: nowrap; }
  .legend_dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: -1px; }
  div.vis-tooltip { background: #2a2a2a; color: #dcddde; border: 1px solid #444; border-radius: 6px; font-family: inherit; font-size: 12px; }
</style>
</head>
<body>
<div id="top_bar">
  <h1>__TITLE__</h1>
  <span class="muted">__SUMMARY__</span>
  <input id="search_box" type="text" placeholder="Find a thing, press Enter">
  <label class="muted"><input id="label_switch" type="checkbox" checked> Show link labels</label>
  <label class="muted">Spacing <input id="spacing_slider" type="range" min="80" max="500" value="220"></label>
  <span id="legend" class="muted"></span>
  <span class="muted">Thicker line = stronger link &middot; dashed = only OLD notes &middot; click a dot to see its notes</span>
</div>
<div id="main">
  <div id="graph_area"></div>
  <div id="side_panel"><span class="muted">Click a dot to see the notes that mention it.</span></div>
</div>
<script>
// ---------------------------------------------------------------
// The data written by graph_picture.py
// ---------------------------------------------------------------
const NODE_LIST = __NODES_JSON__;
const LINK_LIST = __LINKS_JSON__;
const NOTES_BY_NODE = __NOTES_JSON__;

// ---------------------------------------------------------------
// Colours (dark background, like Obsidian)
// ---------------------------------------------------------------
const BACKGROUND_COLOR = "#1e1e1e";

// One colour per kind of thing (chosen to be easy to tell apart on a dark background).
const GROUP_COLORS = {
  person: "#f2c94c",
  fact: "#56ccf2",
  preference: "#ff7eb6",
  project: "#6fcf97",
  setup: "#bb86fc",
  other: "#a0a0a0",
};
const GROUP_NAMES = {
  person: "Person (speaker)",
  fact: "Fact",
  preference: "Preference",
  project: "Project",
  setup: "Setup",
  other: "Other",
};

const DIM_NODE_COLOR = { background: "#333333", border: "#333333", highlight: { background: "#333333", border: "#333333" }, hover: { background: "#333333", border: "#333333" } };
const TEXT_COLOR = "#f0f0f0";
const DIM_TEXT_COLOR = "#4a4a4a";

// Lines are a darker grey than the text, so the labels stand out.
const LINK_COLOR = { color: "#4d4d4d", highlight: "#d0d0d0", hover: "#d0d0d0" };
const BRIGHT_LINK_COLOR = { color: "#cfcfcf", highlight: "#cfcfcf", hover: "#cfcfcf" };
const DIM_LINK_COLOR = { color: "#262626", highlight: "#262626", hover: "#262626" };
const LINK_TEXT_COLOR = "#e8e8e8";

// Every word gets a dark outline (the background colour), so text stays
// readable even when it sits on top of a line.
const TEXT_OUTLINE_WIDTH = 4;

// The colour of one dot, from its kind ("person", "fact", ...).
function make_node_color(group_name) {
  const main_color = GROUP_COLORS[group_name] || GROUP_COLORS.other;
  return {
    background: main_color,
    border: main_color,
    highlight: { background: main_color, border: "#ffffff" },
    hover: { background: main_color, border: "#ffffff" },
  };
}

// ---------------------------------------------------------------
// Mouse-over text: keep its line breaks (one line per note)
// ---------------------------------------------------------------
function make_tooltip(text) {
  const tooltip_box = document.createElement("div");
  tooltip_box.style.whiteSpace = "pre-wrap";
  tooltip_box.style.maxWidth = "380px";
  tooltip_box.textContent = text;
  return tooltip_box;
}

for (const node of NODE_LIST) {
  node.title = make_tooltip(node.title);
  node.color = make_node_color(node.group_name);
}
for (const link of LINK_LIST) {
  link.title = make_tooltip(link.title);
}

// ---------------------------------------------------------------
// Build the network (vis-network draws it and moves it with physics)
// ---------------------------------------------------------------
const nodes = new vis.DataSet(NODE_LIST);
const links = new vis.DataSet(LINK_LIST);

const options = {
  nodes: {
    shape: "dot",
    font: { color: TEXT_COLOR, size: 14, strokeWidth: TEXT_OUTLINE_WIDTH, strokeColor: BACKGROUND_COLOR },
    scaling: { min: 6, max: 30 },
  },
  edges: {
    color: LINK_COLOR,
    font: { color: LINK_TEXT_COLOR, size: 12, strokeWidth: TEXT_OUTLINE_WIDTH, strokeColor: BACKGROUND_COLOR, align: "middle" },
    smooth: { type: "continuous" },
    arrows: { to: { enabled: false, scaleFactor: 0.5 } },
  },
  physics: {
    solver: "forceAtlas2Based",
    // Stronger push between dots and longer links = more space, fewer overlaps.
    // The "Spacing" slider changes springLength and gravitationalConstant live.
    forceAtlas2Based: { gravitationalConstant: -150, centralGravity: 0.005, springLength: 220, springConstant: 0.04, avoidOverlap: 1 },
    stabilization: { iterations: 400 },
  },
  interaction: { hover: true, tooltipDelay: 150 },
};

const graph_area = document.getElementById("graph_area");
const network = new vis.Network(graph_area, { nodes: nodes, edges: links }, options);

// The dot the user clicked (null = none). While a dot is clicked, hovering
// over other dots does not change the highlight.
let clicked_node_id = null;

// ---------------------------------------------------------------
// Highlight one dot and its neighbours; dim everything else
// ---------------------------------------------------------------
function highlight_node(node_id) {
  const bright_node_ids = new Set(network.getConnectedNodes(node_id));
  bright_node_ids.add(node_id);
  const bright_link_ids = new Set(network.getConnectedEdges(node_id));

  const node_changes = [];
  nodes.forEach(function (node) {
    if (bright_node_ids.has(node.id)) {
      node_changes.push({ id: node.id, color: make_node_color(node.group_name), font: { color: TEXT_COLOR } });
    } else {
      node_changes.push({ id: node.id, color: DIM_NODE_COLOR, font: { color: DIM_TEXT_COLOR } });
    }
  });
  nodes.update(node_changes);

  const link_changes = [];
  links.forEach(function (link) {
    if (bright_link_ids.has(link.id)) {
      link_changes.push({ id: link.id, color: BRIGHT_LINK_COLOR, font: { color: LINK_TEXT_COLOR, strokeWidth: TEXT_OUTLINE_WIDTH } });
    } else {
      link_changes.push({ id: link.id, color: DIM_LINK_COLOR, font: { color: "rgba(0,0,0,0)", strokeWidth: 0 } });
    }
  });
  links.update(link_changes);
}

// ---------------------------------------------------------------
// Put every dot and line back to its normal colour
// ---------------------------------------------------------------
function clear_highlight() {
  const node_changes = [];
  nodes.forEach(function (node) {
    node_changes.push({ id: node.id, color: make_node_color(node.group_name), font: { color: TEXT_COLOR } });
  });
  nodes.update(node_changes);

  const link_changes = [];
  links.forEach(function (link) {
    link_changes.push({ id: link.id, color: LINK_COLOR, font: { color: LINK_TEXT_COLOR, strokeWidth: TEXT_OUTLINE_WIDTH } });
  });
  links.update(link_changes);
}

// ---------------------------------------------------------------
// Show the notes of one dot in the side panel
// (text is added with textContent, so note text can never break the page)
// ---------------------------------------------------------------
function show_notes(node_id) {
  const side_panel = document.getElementById("side_panel");
  side_panel.innerHTML = "";

  const node = nodes.get(node_id);
  const node_notes = NOTES_BY_NODE[node_id] || [];

  const heading = document.createElement("h2");
  heading.textContent = node.label;
  side_panel.appendChild(heading);

  const count_line = document.createElement("div");
  count_line.className = "muted";
  count_line.textContent = node_notes.length + " notes, " + network.getConnectedEdges(node_id).length + " links";
  side_panel.appendChild(count_line);

  for (const note of node_notes) {
    const note_box = document.createElement("div");
    note_box.className = "note";
    if (note.status === "OLD") {
      note_box.className = "note old";
    }

    const when_line = document.createElement("div");
    when_line.className = "when";
    let when_text = "turn " + note.turn_number + " \\u00b7 " + note.date + " \\u00b7 " + note.speaker + " \\u00b7 " + note.status;
    if (note.status === "OLD" && note.replaced_by) {
      when_text = when_text + " (replaced by " + note.replaced_by + ")";
    }
    when_line.textContent = when_text;

    const text_line = document.createElement("div");
    text_line.textContent = note.text;

    note_box.appendChild(when_line);
    note_box.appendChild(text_line);
    side_panel.appendChild(note_box);
  }
}

// ---------------------------------------------------------------
// Mouse: hover and click
// ---------------------------------------------------------------
network.on("hoverNode", function (event) {
  if (clicked_node_id === null) {
    highlight_node(event.node);
  }
});

network.on("blurNode", function () {
  if (clicked_node_id === null) {
    clear_highlight();
  }
});

network.on("click", function (event) {
  // Clicked on empty space: forget the clicked dot.
  if (event.nodes.length === 0) {
    clicked_node_id = null;
    clear_highlight();
    return;
  }
  clicked_node_id = event.nodes[0];
  highlight_node(clicked_node_id);
  show_notes(clicked_node_id);
});

// ---------------------------------------------------------------
// Search box: press Enter to jump to the first matching thing
// ---------------------------------------------------------------
document.getElementById("search_box").addEventListener("keydown", function (event) {
  if (event.key !== "Enter") {
    return;
  }
  const wanted_text = event.target.value.trim().toLowerCase();
  if (wanted_text === "") {
    return;
  }

  const matches = nodes.get({
    filter: function (node) {
      return node.label.toLowerCase().includes(wanted_text);
    },
  });
  if (matches.length === 0) {
    event.target.style.borderColor = "#e5534b";
    return;
  }
  event.target.style.borderColor = "#444";

  clicked_node_id = matches[0].id;
  network.selectNodes([clicked_node_id]);
  network.focus(clicked_node_id, { scale: 1.3, animation: { duration: 600 } });
  highlight_node(clicked_node_id);
  show_notes(clicked_node_id);
});

// ---------------------------------------------------------------
// Switch: show or hide the link labels
// ---------------------------------------------------------------
document.getElementById("label_switch").addEventListener("change", function (event) {
  let label_size = 0;
  if (event.target.checked) {
    label_size = 11;
  }
  network.setOptions({ edges: { font: { size: label_size } } });
});

// ---------------------------------------------------------------
// Slider: more or less space between the dots
// ---------------------------------------------------------------
document.getElementById("spacing_slider").addEventListener("input", function (event) {
  const spacing = Number(event.target.value);
  network.setOptions({
    physics: {
      forceAtlas2Based: { springLength: spacing, gravitationalConstant: -0.7 * spacing },
    },
  });
  network.startSimulation();
});

// ---------------------------------------------------------------
// Legend: one coloured dot per kind of thing, with how many there are
// ---------------------------------------------------------------
function build_legend() {
  const count_per_group = {};
  for (const node of NODE_LIST) {
    const group_name = node.group_name || "other";
    count_per_group[group_name] = (count_per_group[group_name] || 0) + 1;
  }

  const legend = document.getElementById("legend");
  for (const group_name of Object.keys(GROUP_COLORS)) {
    if (!count_per_group[group_name]) {
      continue;
    }
    const legend_item = document.createElement("span");
    legend_item.className = "legend_item";

    const legend_dot = document.createElement("span");
    legend_dot.className = "legend_dot";
    legend_dot.style.background = GROUP_COLORS[group_name];

    legend_item.appendChild(legend_dot);
    legend_item.appendChild(document.createTextNode(GROUP_NAMES[group_name] + " (" + count_per_group[group_name] + ")"));
    legend.appendChild(legend_item);
  }
}
build_legend();
</script>
</body>
</html>
"""


class GraphPicture:
    """Writes an Obsidian-style HTML picture of a graph.

    Large graphs are cut to the most connected things (config.GRAPH_PICTURE_MAX_NODES),
    so the browser stays smooth; the links between the kept things are all shown.

    Attributes:
        verbose (bool): If True, every function prints what it received and returned.
        max_nodes (int): The most things (dots) drawn.
        number_of_drawn_nodes (int): Dots drawn in the last picture.
        number_of_drawn_links (int): Lines drawn in the last picture.
        number_of_hidden_nodes (int): Things left out of the last picture.

    Example:
        graph_picture = GraphPicture(verbose=False)
        graph_picture.make_picture(graph, "results/graph/picture_sample.html", "Sample chat")
    """

    def __init__(self, verbose=False, max_nodes=config.GRAPH_PICTURE_MAX_NODES):
        """Get the picture maker ready. No model call is made anywhere in this class.

        Args:
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            max_nodes (int): The most things drawn. Must be 1 or more.
                Default: config.GRAPH_PICTURE_MAX_NODES (200).

        Returns:
            None.

        Raises:
            ValueError: If max_nodes is below 1.

        Example:
            graph_picture = GraphPicture(verbose=True, max_nodes=100)
        """
        if max_nodes < 1:
            raise ValueError(f"max_nodes must be 1 or more, not {max_nodes}")

        self.verbose = verbose
        self.max_nodes = max_nodes

        # Numbers about the last picture, for the summary.
        self.number_of_drawn_nodes = 0
        self.number_of_drawn_links = 0
        self.number_of_hidden_nodes = 0

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def make_picture(self, graph, picture_path, title):
        """Write the HTML picture of a graph.

        Steps (each one is a private function below):
            1. _count_links_per_node - how many links touch each thing
            2. _choose_nodes         - keep the most connected things (if too many)
            3. _find_node_groups     - the kind of each thing (person, fact, ...), for its colour
               _make_node_items      - the dots (size = number of links)
            4. _make_link_items      - the lines (thickness = weight, label, arrow)
            5. _make_notes_by_node   - the notes of each dot, for the side panel
            6. _build_html           - put everything into the page

        Args:
            graph (dict): A graph from GraphBuilder.build_graph (labelled or not).
            picture_path (str or pathlib.Path): Where to write the .html file.
            title (str): The title shown at the top of the page.

        Returns:
            pathlib.Path: The path of the written file.

        Example:
            path = graph_picture.make_picture(graph, "results/graph/picture_sample.html", "Sample chat")
        """
        self._print("make_picture", f"received {len(graph['nodes'])} nodes and {len(graph['links'])} links")

        # Steps 1 and 2: choose which things to draw.
        links_per_node = self._count_links_per_node(graph)
        kept_node_keys = self._choose_nodes(graph, links_per_node)

        # Steps 3 to 5: the dots (coloured by kind), the lines and the notes.
        node_groups = self._find_node_groups(graph, kept_node_keys)
        node_items = self._make_node_items(graph, kept_node_keys, links_per_node, node_groups)
        link_items = self._make_link_items(graph, kept_node_keys)
        notes_by_node = self._make_notes_by_node(graph, kept_node_keys)

        # Remember the numbers for the summary.
        self.number_of_drawn_nodes = len(node_items)
        self.number_of_drawn_links = len(link_items)
        self.number_of_hidden_nodes = len(graph["nodes"]) - len(node_items)

        # Step 6: write the page.
        summary_text = f"{len(node_items)} things, {len(link_items)} links"
        if self.number_of_hidden_nodes > 0:
            summary_text = summary_text + f" (the {self.number_of_hidden_nodes} least connected things are hidden)"

        html_text = self._build_html(title, node_items, link_items, notes_by_node, summary_text)

        picture_path = Path(picture_path)
        picture_path.parent.mkdir(parents=True, exist_ok=True)
        with open(picture_path, "w", encoding="utf-8") as file:
            file.write(html_text)

        self._print("make_picture", f"wrote {config.show_path(picture_path)}")
        return picture_path

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _count_links_per_node(self, graph):
        """Count how many links touch each thing.

        Args:
            graph (dict): The graph.

        Returns:
            dict: {node key: number of links}. Things with no link get 0.

        Example:
            self._count_links_per_node(graph)  # -> {"melanie": 3, "max": 2, ...}
        """
        links_per_node = {}
        for node_key in graph["nodes"]:
            links_per_node[node_key] = 0

        for link in graph["links"]:
            links_per_node[link["node_a"]] = links_per_node[link["node_a"]] + 1
            links_per_node[link["node_b"]] = links_per_node[link["node_b"]] + 1

        self._print("_count_links_per_node", f"counted links for {len(links_per_node)} things")
        return links_per_node

    def _choose_nodes(self, graph, links_per_node):
        """Choose which things to draw: all of them, or the max_nodes most connected.

        Ties (same number of links) are broken by the number of notes.

        Args:
            graph (dict): The graph.
            links_per_node (dict): From _count_links_per_node.

        Returns:
            set of str: The node keys to draw.

        Example:
            kept_node_keys = self._choose_nodes(graph, links_per_node)
        """
        all_node_keys = list(graph["nodes"].keys())

        # Small graph: draw everything.
        if len(all_node_keys) <= self.max_nodes:
            self._print("_choose_nodes", f"all {len(all_node_keys)} things are drawn")
            return set(all_node_keys)

        # Large graph: sort by number of links, then by number of notes.
        def connection_score(node_key):
            number_of_links = links_per_node[node_key]
            number_of_notes = len(graph["nodes"][node_key]["note_ids"])
            return (number_of_links, number_of_notes)

        sorted_node_keys = sorted(all_node_keys, key=connection_score, reverse=True)
        kept_node_keys = set(sorted_node_keys[:self.max_nodes])

        self._print("_choose_nodes", f"kept the {len(kept_node_keys)} most connected of {len(all_node_keys)} things")
        return kept_node_keys

    def _make_node_key(self, name):
        """Turn a name into a node key: small letters and single spaces (same rule as GraphBuilder).

        Args:
            name (str): Any name, for example a speaker "Melanie ".

        Returns:
            str: The node key, for example "melanie".

        Example:
            self._make_node_key(" MacBook  Air ")  # -> "macbook air"
        """
        words = str(name).split()
        return " ".join(words).lower()

    def _find_node_groups(self, graph, kept_node_keys):
        """Decide the kind of each drawn thing, which sets its colour.

        - "person": the thing is someone who speaks in the chat (a speaker name).
        - otherwise: the most common note type among the notes that mention it
          (fact, preference, project or setup; a tie goes to the type listed
          first in config.NOTE_TYPES).
        - "other": no note type found.

        Args:
            graph (dict): The graph.
            kept_node_keys (set of str): The things drawn.

        Returns:
            dict: {node key: group name}.

        Example:
            self._find_node_groups(graph, kept_node_keys)
            # -> {"melanie": "person", "max": "fact", "macbook air": "setup"}
        """
        # Step 1: the speakers of the chat are the people.
        speaker_keys = set()
        for note in graph["notes"]:
            speaker_keys.add(self._make_node_key(note["speaker"]))

        note_by_id = {}
        for note in graph["notes"]:
            note_by_id[note["note_id"]] = note

        # Step 2: one group per drawn thing.
        node_groups = {}
        for node_key in graph["nodes"]:
            if node_key not in kept_node_keys:
                continue

            if node_key in speaker_keys:
                node_groups[node_key] = "person"
                continue

            # Count the note types of the notes that mention this thing.
            type_counts = {}
            for note_id in graph["nodes"][node_key]["note_ids"]:
                note_type = note_by_id[note_id].get("note_type")
                if note_type is None:
                    continue
                type_counts[note_type] = type_counts.get(note_type, 0) + 1

            # The most common type; ties go to the type listed first in config.NOTE_TYPES.
            best_type = "other"
            best_count = 0
            for note_type in config.NOTE_TYPES:
                count = type_counts.get(note_type, 0)
                if count > best_count:
                    best_type = note_type
                    best_count = count
            node_groups[node_key] = best_type

        self._print("_find_node_groups", f"groups found for {len(node_groups)} things")
        return node_groups

    def _make_node_items(self, graph, kept_node_keys, links_per_node, node_groups):
        """Make the dots for the page.

        Args:
            graph (dict): The graph.
            kept_node_keys (set of str): The things to draw.
            links_per_node (dict): From _count_links_per_node.
            node_groups (dict): From _find_node_groups (sets the colour).

        Returns:
            list of dict: One dot per thing, with the keys vis-network uses:
                id (node key), label (name), value (size: number of links + 1),
                title (the text shown when the mouse is over the dot), and
                group_name (person, fact, preference, project, setup or other).

        Example:
            node_items = self._make_node_items(graph, kept_node_keys, links_per_node, node_groups)
            # node_items[0] -> {"id": "melanie", "label": "Melanie", "value": 4,
            #                   "group_name": "person",
            #                   "title": "Melanie (person)\\n3 links, 4 notes"}
        """
        node_items = []
        for node_key in graph["nodes"]:
            if node_key not in kept_node_keys:
                continue

            node = graph["nodes"][node_key]
            number_of_links = links_per_node[node_key]
            number_of_notes = len(node["note_ids"])

            group_name = node_groups[node_key]

            node_items.append({
                "id": node_key,
                "label": node["name"],
                "value": number_of_links + 1,
                "group_name": group_name,
                "title": f"{node['name']} ({group_name})\n{number_of_links} links, {number_of_notes} notes",
            })

        self._print("_make_node_items", f"{len(node_items)} dots")
        return node_items

    def _make_link_items(self, graph, kept_node_keys):
        """Make the lines for the page.

        Line thickness grows with the weight (1 to 6 pixels, the strongest link
        gets 6). A link with a label gets an arrow from label_from to label_to
        and shows the label. A link whose notes are all OLD is dashed.

        Args:
            graph (dict): The graph.
            kept_node_keys (set of str): The things drawn; links to hidden
                things are left out.

        Returns:
            list of dict: One line per link, with the keys vis-network uses:
                id, from, to, width, dashes, label, arrows, title.

        Example:
            link_items = self._make_link_items(graph, kept_node_keys)
            # link_items[0] -> {"from": "melanie", "to": "max", "label": "owns", "width": 6, ...}
        """
        # The strongest weight, used to scale the line thickness.
        strongest_weight = 0.0
        for link in graph["links"]:
            if link["weight"] > strongest_weight:
                strongest_weight = link["weight"]

        # Look up note texts by id, for the mouse-over text.
        note_by_id = {}
        for note in graph["notes"]:
            note_by_id[note["note_id"]] = note

        link_items = []
        for link_number, link in enumerate(graph["links"]):

            # Leave out links to hidden things.
            if link["node_a"] not in kept_node_keys or link["node_b"] not in kept_node_keys:
                continue

            # Thickness: from 1 (weakest) to 6 (strongest).
            width = 1.0
            if strongest_weight > 0:
                width = 1.0 + 5.0 * link["weight"] / strongest_weight

            link_item = {
                "id": f"link_{link_number}",
                "from": link["node_a"],
                "to": link["node_b"],
                "width": round(width, 2),
                "dashes": link["only_old_notes"],
                "title": self._make_link_hover_text(link, graph, note_by_id),
            }

            # A labelled link: arrow in the label's direction, and the label text.
            if link.get("label") is not None:
                link_item["from"] = link["label_from"]
                link_item["to"] = link["label_to"]
                link_item["label"] = link["label"]
                link_item["arrows"] = "to"

            link_items.append(link_item)

        self._print("_make_link_items", f"{len(link_items)} lines (strongest weight {strongest_weight:.2f})")
        return link_items

    def _make_link_hover_text(self, link, graph, note_by_id):
        """Write the text shown when the mouse is over a line: the link, its weight and its notes.

        Args:
            link (dict): One link.
            graph (dict): The graph (for the names).
            note_by_id (dict): Every note, by note id.

        Returns:
            str: Several lines of plain text.

        Example:
            Melanie -> owns -> Max
            weight 1.72, 2 notes
            - Melanie adopted a puppy named Max.
            - Melanie takes Max to the beach every Sunday.
        """
        # First line: the link, as a sentence if it has a label.
        if link.get("label") is not None:
            from_name = graph["nodes"][link["label_from"]]["name"]
            to_name = graph["nodes"][link["label_to"]]["name"]
            first_line = f"{from_name} -> {link['label']} -> {to_name}"
        else:
            first_line = f"{link['name_a']} -- {link['name_b']}"

        lines = [first_line, f"weight {link['weight']:.2f}, {link['note_count']} notes"]

        # Then every note of the link.
        for note_id in link["note_ids"]:
            note = note_by_id[note_id]
            old_text = ""
            if note.get("status") == "OLD":
                old_text = " (OLD)"
            lines.append(f"- {note['text']}{old_text}")

        return "\n".join(lines)

    def _make_notes_by_node(self, graph, kept_node_keys):
        """Collect the notes of every drawn thing, oldest turn first, for the side panel.

        Args:
            graph (dict): The graph.
            kept_node_keys (set of str): The things drawn.

        Returns:
            dict: {node key: [{"turn_number", "date", "speaker", "status",
                "replaced_by", "text"}, ...]}

        Example:
            notes_by_node = self._make_notes_by_node(graph, kept_node_keys)
            # notes_by_node["max"][0]["text"] -> "Melanie adopted a puppy named Max."
        """
        note_by_id = {}
        for note in graph["notes"]:
            note_by_id[note["note_id"]] = note

        notes_by_node = {}
        for node_key in graph["nodes"]:
            if node_key not in kept_node_keys:
                continue

            node_notes = []
            for note_id in graph["nodes"][node_key]["note_ids"]:
                note = note_by_id[note_id]
                node_notes.append({
                    "turn_number": note["turn_number"],
                    "date": note["date"],
                    "speaker": note["speaker"],
                    "status": note.get("status", "current"),
                    "replaced_by": note.get("replaced_by"),
                    "text": note["text"],
                })

            # Oldest turn first, so the side panel reads like a timeline.
            node_notes.sort(key=lambda node_note: node_note["turn_number"])
            notes_by_node[node_key] = node_notes

        self._print("_make_notes_by_node", f"notes collected for {len(notes_by_node)} things")
        return notes_by_node

    def _to_safe_json(self, value):
        """Write a value as JSON that is safe to put inside the page's <script> block.

        "</" is written as "<\\/", so a note containing "</script>" cannot end the
        script block early (JSON reads both forms the same way).

        Args:
            value: Anything that can be written as JSON.

        Returns:
            str: The JSON text.

        Example:
            self._to_safe_json({"text": "</script>"})  # -> '{"text": "<\\/script>"}'
        """
        json_text = json.dumps(value, ensure_ascii=False)
        return json_text.replace("</", "<\\/")

    def _escape_html_text(self, text):
        """Make text safe to show inside the page's HTML (for the title and summary).

        Args:
            text (str): Any text.

        Returns:
            str: The text with &, <, > and " written as HTML codes.

        Example:
            self._escape_html_text("A & B")  # -> "A &amp; B"
        """
        safe_text = text.replace("&", "&amp;")
        safe_text = safe_text.replace("<", "&lt;")
        safe_text = safe_text.replace(">", "&gt;")
        safe_text = safe_text.replace('"', "&quot;")
        return safe_text

    def _build_html(self, title, node_items, link_items, notes_by_node, summary_text):
        """Fill the page template with the title, the dots, the lines and the notes.

        Args:
            title (str): The page title.
            node_items (list of dict): From _make_node_items.
            link_items (list of dict): From _make_link_items.
            notes_by_node (dict): From _make_notes_by_node.
            summary_text (str): A short line such as "12 things, 15 links".

        Returns:
            str: The full HTML page.

        Example:
            html_text = self._build_html("Sample chat", node_items, link_items, notes_by_node, "2 things, 1 links")
        """
        html_text = PICTURE_HTML_TEMPLATE
        html_text = html_text.replace("__TITLE__", self._escape_html_text(title))
        html_text = html_text.replace("__SUMMARY__", self._escape_html_text(summary_text))
        html_text = html_text.replace("__NODES_JSON__", self._to_safe_json(node_items))
        html_text = html_text.replace("__LINKS_JSON__", self._to_safe_json(link_items))
        html_text = html_text.replace("__NOTES_JSON__", self._to_safe_json(notes_by_node))

        self._print("_build_html", f"page is {len(html_text):,} characters long")
        return html_text

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print. Cut to config.GRAPH_PRINT_MAX_CHARACTERS.

        Returns:
            None.

        Example:
            self._print("_choose_nodes", "all 7 things are drawn")
            # prints:  [GraphPicture._choose_nodes] all 7 things are drawn
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[GraphPicture.{function_name}] {message}")
