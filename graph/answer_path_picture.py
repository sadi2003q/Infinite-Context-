"""
Phase 3, Stage 4: a picture of the path one answer took through the graph.

After a question is answered (GraphSearch -> TurnScorer -> GraphAnswerer),
this file writes ONE HTML page that shows how the search reached the answer.
It looks like the graph picture of Stage 3 (graph_picture.py), but:

    - starting nodes (the question's words) have an orange ring
    - nodes on the search path are bright; their size shows their PageRank score
    - every other node is dim grey
    - path links (links whose notes were picked) are gold; other links are dim
    - the side panel shows the question, the answer and the steps:
        1. starting nodes
        2. best nodes after Personalized PageRank (with scores)
        3. picked notes (click one to light up its nodes)
        4. turns opened (borrowed idea 1) and turns read (window)
    - the "Replay" button plays the search step by step:
        starting nodes light up -> score spreads to the other path nodes,
        best first -> the gold path links appear

No model calls, and no new Python library: the drawing library (vis-network)
is loaded by the browser from the internet, like graph_picture.py.

How to use it:

    from graph.answer_path_picture import AnswerPathPicture

    answer_path_picture = AnswerPathPicture(verbose=True)
    answer_path_picture.make_answer_picture(graph, search_result, turn_choice, answer_result,
                                            turns, "results/graph/answer_path_sample_1.html")

Public functions (call these from other files):
    make_answer_picture(graph, search_result, turn_choice, answer_result, turns, picture_path)

Private functions (start with "_"): small steps used inside the class. The
ones it shares with the Stage 3 picture (_count_links_per_node, _choose_nodes,
_find_node_groups, _make_node_items, _make_link_items, _make_notes_by_node,
_to_safe_json, _escape_html_text) come from GraphPicture.
"""

from pathlib import Path

import config
from graph.graph_picture import GraphPicture


# ------------------------------------------------------------------
# The HTML page
# ------------------------------------------------------------------
# Python fills in the placeholders written like __THIS__ (plain text
# replacement, because the page is full of { and } characters):
#     __TITLE__          the page title
#     __NODES_JSON__     the dots, as JSON
#     __LINKS_JSON__     the lines, as JSON
#     __NOTES_JSON__     the notes of every dot, as JSON
#     __ANSWER_JSON__    the question, answer and search steps, as JSON
ANSWER_PATH_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  body { margin: 0; background: #1e1e1e; color: #dcddde; font-family: -apple-system, "Segoe UI", Ubuntu, sans-serif; }
  #top_bar { padding: 10px 16px; border-bottom: 1px solid #333; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
  #top_bar h1 { font-size: 16px; font-weight: 500; margin: 0; }
  .muted { color: #8a8a8a; font-size: 13px; }
  button { background: #2f2f2f; color: #f0f0f0; border: 1px solid #555; border-radius: 6px; padding: 5px 12px; cursor: pointer; }
  button:hover { border-color: #ffd166; }
  #main { display: flex; height: calc(100vh - 52px); }
  #graph_area { flex: 1; }
  #side_panel { width: 420px; border-left: 1px solid #333; padding: 14px 16px; overflow-y: auto; font-size: 13px; line-height: 1.45; }
  #side_panel h2 { font-size: 14px; font-weight: 600; margin: 16px 0 6px 0; color: #f0f0f0; }
  .question_box { font-size: 15px; color: #f0f0f0; }
  .answer_box { font-size: 15px; background: #26301f; border-left: 3px solid #6fcf97; padding: 8px 10px; margin-top: 8px; white-space: pre-wrap; }
  .step { border-left: 3px solid #333; padding-left: 10px; margin-bottom: 4px; }
  .step.active { border-left-color: #ffd166; }
  .row { padding: 3px 0; border-top: 1px solid #2c2c2c; }
  .row.clickable { cursor: pointer; }
  .row.clickable:hover { background: #2a2a2a; }
  .row.old { color: #8a8a8a; }
  .tag { display: inline-block; font-size: 11px; padding: 0 5px; border-radius: 4px; background: #333; color: #ccc; margin-right: 4px; }
  .tag.opened { background: #5a4a14; color: #ffd166; }
  .legend_item { margin-right: 10px; white-space: nowrap; }
  .legend_dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: -1px; }
  div.vis-tooltip { background: #2a2a2a; color: #dcddde; border: 1px solid #444; border-radius: 6px; font-family: inherit; font-size: 12px; }
</style>
</head>
<body>
<div id="top_bar">
  <h1>__TITLE__</h1>
  <button id="replay_button">&#9654; Replay the search</button>
  <button id="show_all_button">Show whole path</button>
  <span class="legend_item"><span class="legend_dot" style="background:#ff9f43"></span>starting node (ring)</span>
  <span class="legend_item"><span class="legend_dot" style="background:#ffd166"></span>path link (its notes were picked)</span>
  <span class="muted">bigger dot = higher PageRank score &middot; grey = not on the path &middot; click a dot to see its notes</span>
</div>
<div id="main">
  <div id="graph_area"></div>
  <div id="side_panel"></div>
</div>
<script>
// ---------------------------------------------------------------
// The data written by answer_path_picture.py
// ---------------------------------------------------------------
const NODE_LIST = __NODES_JSON__;
const LINK_LIST = __LINKS_JSON__;
const NOTES_BY_NODE = __NOTES_JSON__;
const ANSWER_DATA = __ANSWER_JSON__;

// ---------------------------------------------------------------
// Colours
// ---------------------------------------------------------------
const BACKGROUND_COLOR = "#1e1e1e";
const GROUP_COLORS = {
  person: "#f2c94c", fact: "#56ccf2", preference: "#ff7eb6",
  project: "#6fcf97", setup: "#bb86fc", other: "#a0a0a0",
};
const START_RING_COLOR = "#ff9f43";
const PATH_LINK_COLOR = "#ffd166";
const DIM_NODE_COLOR = "#3a3a3a";
const DIM_TEXT_COLOR = "#5a5a5a";
const TEXT_COLOR = "#f0f0f0";
const DIM_LINK_COLOR = "#2c2c2c";
const TEXT_OUTLINE_WIDTH = 4;

function make_tooltip(text) {
  const tooltip_box = document.createElement("div");
  tooltip_box.style.whiteSpace = "pre-wrap";
  tooltip_box.style.maxWidth = "380px";
  tooltip_box.textContent = text;
  return tooltip_box;
}

// How a dot looks when it is "on" (lit) or "off" (dim).
function node_look(node, is_lit) {
  if (!is_lit) {
    return {
      id: node.id,
      color: { background: DIM_NODE_COLOR, border: DIM_NODE_COLOR, highlight: { background: DIM_NODE_COLOR, border: "#888" } },
      borderWidth: 1,
      font: { color: DIM_TEXT_COLOR },
    };
  }
  const main_color = GROUP_COLORS[node.group_name] || GROUP_COLORS.other;
  let border_color = main_color;
  let border_width = 1;
  if (node.is_start) {
    border_color = START_RING_COLOR;
    border_width = 5;
  }
  return {
    id: node.id,
    color: { background: main_color, border: border_color, highlight: { background: main_color, border: "#ffffff" } },
    borderWidth: border_width,
    font: { color: TEXT_COLOR },
  };
}

// How a line looks when it is lit (gold path link) or dim.
function link_look(link, is_lit) {
  if (is_lit) {
    return { id: link.id, color: { color: PATH_LINK_COLOR, highlight: PATH_LINK_COLOR }, width: link.base_width + 2, font: { color: TEXT_COLOR, strokeWidth: TEXT_OUTLINE_WIDTH } };
  }
  return { id: link.id, color: { color: DIM_LINK_COLOR, highlight: "#888" }, width: 1, font: { color: "rgba(0,0,0,0)", strokeWidth: 0 } };
}

for (const node of NODE_LIST) {
  node.title = make_tooltip(node.title);
}
for (const link of LINK_LIST) {
  link.title = make_tooltip(link.title);
  link.base_width = link.width;
}

// ---------------------------------------------------------------
// Build the network
// ---------------------------------------------------------------
const nodes = new vis.DataSet(NODE_LIST);
const links = new vis.DataSet(LINK_LIST);

const options = {
  nodes: {
    shape: "dot",
    font: { color: TEXT_COLOR, size: 14, strokeWidth: TEXT_OUTLINE_WIDTH, strokeColor: BACKGROUND_COLOR },
    scaling: { min: 6, max: 34 },
  },
  edges: {
    font: { size: 12, strokeWidth: TEXT_OUTLINE_WIDTH, strokeColor: BACKGROUND_COLOR, align: "middle" },
    smooth: { type: "continuous" },
    arrows: { to: { enabled: false, scaleFactor: 0.5 } },
  },
  physics: {
    solver: "forceAtlas2Based",
    forceAtlas2Based: { gravitationalConstant: -150, centralGravity: 0.005, springLength: 220, springConstant: 0.04, avoidOverlap: 1 },
    stabilization: { iterations: 400 },
  },
  interaction: { hover: true, tooltipDelay: 150 },
};

const network = new vis.Network(document.getElementById("graph_area"), { nodes: nodes, edges: links }, options);

// ---------------------------------------------------------------
// Light up a set of dots and lines; dim the rest
// ---------------------------------------------------------------
function show_state(lit_node_ids, lit_link_ids) {
  const node_changes = [];
  for (const node of NODE_LIST) {
    node_changes.push(node_look(node, lit_node_ids.has(node.id)));
  }
  nodes.update(node_changes);

  const link_changes = [];
  for (const link of LINK_LIST) {
    link_changes.push(link_look(link, lit_link_ids.has(link.id)));
  }
  links.update(link_changes);
}

// The whole path: every path dot and every gold link.
function show_whole_path() {
  stop_replay();
  const lit_node_ids = new Set();
  for (const node of NODE_LIST) {
    if (node.is_path) {
      lit_node_ids.add(node.id);
    }
  }
  const lit_link_ids = new Set();
  for (const link of LINK_LIST) {
    if (link.is_path) {
      lit_link_ids.add(link.id);
    }
  }
  show_state(lit_node_ids, lit_link_ids);
  mark_active_step(0);
}

// ---------------------------------------------------------------
// Replay: starting nodes -> other path nodes, best first -> gold links
// ---------------------------------------------------------------
let replay_timers = [];

function stop_replay() {
  for (const timer of replay_timers) {
    clearTimeout(timer);
  }
  replay_timers = [];
}

function replay_search() {
  stop_replay();
  const lit_node_ids = new Set();
  const lit_link_ids = new Set();
  show_state(lit_node_ids, lit_link_ids);

  // Step 1: the starting nodes.
  let delay = 400;
  replay_timers.push(setTimeout(function () {
    for (const node of NODE_LIST) {
      if (node.is_start) {
        lit_node_ids.add(node.id);
      }
    }
    show_state(lit_node_ids, lit_link_ids);
    mark_active_step(1);
  }, delay));

  // Step 2: the other path nodes, highest score first.
  const other_path_nodes = NODE_LIST.filter(function (node) { return node.is_path && !node.is_start; });
  other_path_nodes.sort(function (first, second) { return second.score - first.score; });
  for (const node of other_path_nodes) {
    delay = delay + 450;
    replay_timers.push(setTimeout(function () {
      lit_node_ids.add(node.id);
      show_state(lit_node_ids, lit_link_ids);
      mark_active_step(2);
    }, delay));
  }

  // Step 3: the gold path links (the links of the picked notes).
  delay = delay + 600;
  replay_timers.push(setTimeout(function () {
    for (const link of LINK_LIST) {
      if (link.is_path) {
        lit_link_ids.add(link.id);
      }
    }
    show_state(lit_node_ids, lit_link_ids);
    mark_active_step(3);
  }, delay));

  // Step 4: the turns.
  delay = delay + 800;
  replay_timers.push(setTimeout(function () { mark_active_step(4); }, delay));
}

// ---------------------------------------------------------------
// Side panel: question, answer and the four steps
// (all text is added with textContent, so it can never break the page)
// ---------------------------------------------------------------
const side_panel = document.getElementById("side_panel");
const step_boxes = {};

function add_element(parent, tag_name, class_name, text) {
  const element = document.createElement(tag_name);
  if (class_name) {
    element.className = class_name;
  }
  if (text !== undefined && text !== null) {
    element.textContent = text;
  }
  parent.appendChild(element);
  return element;
}

function mark_active_step(step_number) {
  for (const key of Object.keys(step_boxes)) {
    step_boxes[key].className = "step";
  }
  if (step_boxes[step_number]) {
    step_boxes[step_number].className = "step active";
  }
}

function build_side_panel() {
  add_element(side_panel, "div", "muted", "Question");
  add_element(side_panel, "div", "question_box", ANSWER_DATA.question);
  add_element(side_panel, "div", "answer_box", ANSWER_DATA.answer);
  add_element(side_panel, "div", "muted", "Answered by " + ANSWER_DATA.model_name);

  // Step 1: starting nodes.
  step_boxes[1] = add_element(side_panel, "div", "step");
  let start_title = "1. Starting nodes (question words)";
  if (ANSWER_DATA.used_fallback) {
    start_title = "1. Starting nodes (no word matched: speakers used)";
  }
  add_element(step_boxes[1], "h2", null, start_title);
  for (const start_node of ANSWER_DATA.start_nodes) {
    const row = add_element(step_boxes[1], "div", "row clickable", start_node.name + "  (weight " + start_node.weight + ")");
    row.addEventListener("click", function () { focus_nodes([start_node.id]); });
  }

  // Step 2: best nodes.
  step_boxes[2] = add_element(side_panel, "div", "step");
  add_element(step_boxes[2], "h2", null, "2. Best nodes after Personalized PageRank");
  for (const top_node of ANSWER_DATA.top_nodes) {
    const row = add_element(step_boxes[2], "div", "row clickable", top_node.score.toFixed(4) + "   " + top_node.name);
    row.addEventListener("click", function () { focus_nodes([top_node.id]); });
  }

  // Step 3: picked notes.
  step_boxes[3] = add_element(side_panel, "div", "step");
  add_element(step_boxes[3], "h2", null, "3. Picked notes (" + ANSWER_DATA.picked_notes.length + ", click one)");
  for (const picked_note of ANSWER_DATA.picked_notes) {
    let class_name = "row clickable";
    if (picked_note.status === "OLD") {
      class_name = "row clickable old";
    }
    const row = add_element(step_boxes[3], "div", class_name);
    add_element(row, "span", "tag", "#" + picked_note.rank);
    add_element(row, "span", "tag", "turn " + picked_note.turn_number);
    if (picked_note.status === "OLD") {
      add_element(row, "span", "tag", "OLD");
    }
    add_element(row, "span", null, picked_note.text);
    row.addEventListener("click", function () { focus_nodes(picked_note.node_ids); });
  }

  // Step 4: turns opened and read.
  step_boxes[4] = add_element(side_panel, "div", "step");
  add_element(step_boxes[4], "h2", null, "4. Turns read (" + ANSWER_DATA.mode + ", window " + ANSWER_DATA.window_size + ")");
  if (ANSWER_DATA.read_turns.length === 0) {
    add_element(step_boxes[4], "div", "muted", "No turn was opened.");
  }
  for (const read_turn of ANSWER_DATA.read_turns) {
    const row = add_element(step_boxes[4], "div", "row");
    if (read_turn.opened) {
      add_element(row, "span", "tag opened", "opened");
    } else {
      add_element(row, "span", "tag", "window");
    }
    add_element(row, "span", "tag", "turn " + read_turn.turn_number);
    add_element(row, "span", null, read_turn.speaker + ": " + read_turn.text);
  }

  // Notes of a clicked dot go here.
  add_element(side_panel, "h2", null, "Notes of the clicked dot");
  add_element(side_panel, "div", "muted", "Click a dot in the graph.").id = "clicked_notes";
}

// Light up some dots, centre the view on them, and show the first one's notes.
function focus_nodes(node_ids) {
  stop_replay();
  const lit_node_ids = new Set(node_ids);
  const lit_link_ids = new Set();
  for (const link of LINK_LIST) {
    if (lit_node_ids.has(link.from) && lit_node_ids.has(link.to)) {
      lit_link_ids.add(link.id);
    }
  }
  show_state(lit_node_ids, lit_link_ids);
  network.fit({ nodes: node_ids, animation: { duration: 600 } });
  if (node_ids.length > 0) {
    show_clicked_notes(node_ids[0]);
  }
}

function show_clicked_notes(node_id) {
  const notes_box = document.getElementById("clicked_notes");
  notes_box.innerHTML = "";
  notes_box.className = "";
  const node = nodes.get(node_id);
  add_element(notes_box, "div", null, node.label);
  for (const note of (NOTES_BY_NODE[node_id] || [])) {
    let class_name = "row";
    if (note.status === "OLD") {
      class_name = "row old";
    }
    add_element(notes_box, "div", class_name, "turn " + note.turn_number + " \\u00b7 " + note.status + " \\u00b7 " + note.text);
  }
}

network.on("click", function (event) {
  if (event.nodes.length > 0) {
    show_clicked_notes(event.nodes[0]);
  }
});

document.getElementById("replay_button").addEventListener("click", replay_search);
document.getElementById("show_all_button").addEventListener("click", show_whole_path);

build_side_panel();
show_whole_path();
network.once("stabilizationIterationsDone", function () { replay_search(); });
</script>
</body>
</html>
"""


class AnswerPathPicture(GraphPicture):
    """Writes an HTML page showing the path one answer took through the graph.

    Built on GraphPicture (graph_picture.py): it draws the graph the same way,
    then marks the search path and adds the question, answer and steps.

    Attributes:
        verbose (bool): If True, every function prints what it received and returned.
        max_nodes (int): The most things drawn (path nodes are always drawn).

    Example:
        answer_path_picture = AnswerPathPicture()
        answer_path_picture.make_answer_picture(graph, search_result, turn_choice, answer_result, turns, path)
    """

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def make_answer_picture(self, graph, search_result, turn_choice, answer_result, turns, picture_path):
        """Write the answer-path HTML page.

        Steps (each one is a private function below):
            1. choose the dots to draw (the most connected, plus every path node)
            2. _make_node_items (from GraphPicture), then _mark_path_nodes
            3. _make_link_items (from GraphPicture), then _mark_path_links
            4. _make_answer_data - question, answer and the search steps
            5. _build_answer_html

        Args:
            graph (dict): The graph that was searched (labelled or not).
            search_result (dict): From GraphSearch.search.
            turn_choice (dict): From TurnScorer.choose_turns.
            answer_result (dict): From GraphAnswerer.answer.
            turns (list of dict): The conversation's turns (common format).
            picture_path (str or pathlib.Path): Where to write the .html file.

        Returns:
            pathlib.Path: The path of the written file.

        Example:
            path = answer_path_picture.make_answer_picture(graph, search_result, turn_choice,
                                                           answer_result, turns, "results/graph/answer_path_sample_1.html")
        """
        self._print("make_answer_picture", f"received question: {search_result['question']}")

        # Step 1: the dots to draw. Path nodes are always drawn, even in a big graph.
        links_per_node = self._count_links_per_node(graph)
        kept_node_keys = self._choose_nodes(graph, links_per_node)
        for node_key in search_result["path_node_scores"]:
            kept_node_keys.add(node_key)

        # Step 2: the dots, marked as start / path / other.
        node_groups = self._find_node_groups(graph, kept_node_keys)
        node_items = self._make_node_items(graph, kept_node_keys, links_per_node, node_groups)
        node_items = self._mark_path_nodes(node_items, search_result)

        # Step 3: the lines, marked as path links or not.
        link_items = self._make_link_items(graph, kept_node_keys)
        link_items = self._mark_path_links(link_items, graph, search_result)

        notes_by_node = self._make_notes_by_node(graph, kept_node_keys)

        # Step 4: the side panel data.
        answer_data = self._make_answer_data(graph, search_result, turn_choice, answer_result, turns)

        # Step 5: write the page.
        title = f"Answer path: {search_result['question']}"
        html_text = self._build_answer_html(title, node_items, link_items, notes_by_node, answer_data)

        picture_path = Path(picture_path)
        picture_path.parent.mkdir(parents=True, exist_ok=True)
        with open(picture_path, "w", encoding="utf-8") as file:
            file.write(html_text)

        self._print("make_answer_picture", f"wrote {config.show_path(picture_path)}")
        return picture_path

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _mark_path_nodes(self, node_items, search_result):
        """Mark each dot as a starting node, a path node or neither, and size path nodes by score.

        Args:
            node_items (list of dict): From GraphPicture._make_node_items.
            search_result (dict): From GraphSearch.search (start_nodes, path_node_scores).

        Returns:
            list of dict: The same dots, each with the added keys is_start,
                is_path and score; "value" (size) is 5 to 30 for path nodes by
                score, and 1 for the others.

        Example:
            node_items = self._mark_path_nodes(node_items, search_result)
            # {"id": "max", "is_path": True, "is_start": False, "score": 0.31, "value": 30, ...}
        """
        path_node_scores = search_result["path_node_scores"]

        # The highest score on the path, to scale the dot sizes.
        highest_score = 0.0
        for node_key in path_node_scores:
            if path_node_scores[node_key] > highest_score:
                highest_score = path_node_scores[node_key]

        for node_item in node_items:
            node_key = node_item["id"]
            is_path = node_key in path_node_scores
            node_score = path_node_scores.get(node_key, 0.0)

            node_item["is_start"] = node_key in search_result["start_nodes"]
            node_item["is_path"] = is_path
            node_item["score"] = node_score

            # Size: path nodes by score, every other node small.
            if is_path and highest_score > 0:
                node_item["value"] = round(5 + 25 * node_score / highest_score, 2)
            else:
                node_item["value"] = 1

            # Add the score to the mouse-over text.
            if is_path:
                node_item["title"] = node_item["title"] + f"\nPageRank score: {node_score:.4f}"
            if node_item["is_start"]:
                node_item["title"] = node_item["title"] + "\nStarting node (matched the question)"

        self._print("_mark_path_nodes", f"{len(path_node_scores)} path nodes, {len(search_result['start_nodes'])} starting nodes")
        return node_items

    def _mark_path_links(self, link_items, graph, search_result):
        """Mark a line as a path link when at least one of its notes was picked.

        GraphPicture._make_link_items names each line "link_<position in graph['links']>",
        so the position leads back to the link and its notes.

        Args:
            link_items (list of dict): From GraphPicture._make_link_items.
            graph (dict): The graph.
            search_result (dict): From GraphSearch.search (picked_notes).

        Returns:
            list of dict: The same lines, each with the added key is_path.

        Example:
            link_items = self._mark_path_links(link_items, graph, search_result)
            # {"id": "link_0", "from": "melanie", "to": "max", "is_path": True, ...}
        """
        picked_note_ids = set()
        for picked_note in search_result["picked_notes"]:
            picked_note_ids.add(picked_note["note_id"])

        number_of_path_links = 0
        for link_item in link_items:
            link_position = int(link_item["id"].replace("link_", ""))
            link = graph["links"][link_position]

            is_path = False
            for note_id in link["note_ids"]:
                if note_id in picked_note_ids:
                    is_path = True

            link_item["is_path"] = is_path
            if is_path:
                number_of_path_links = number_of_path_links + 1

        self._print("_mark_path_links", f"{number_of_path_links} gold path links")
        return link_items

    def _make_answer_data(self, graph, search_result, turn_choice, answer_result, turns):
        """Collect what the side panel shows: question, answer and the four search steps.

        Args:
            graph (dict): The graph (for the node names).
            search_result (dict): From GraphSearch.search.
            turn_choice (dict): From TurnScorer.choose_turns.
            answer_result (dict): From GraphAnswerer.answer.
            turns (list of dict): The conversation's turns.

        Returns:
            dict: With the keys question, answer, model_name, used_fallback,
                start_nodes, top_nodes, picked_notes, mode, window_size, read_turns.

        Example:
            answer_data = self._make_answer_data(graph, search_result, turn_choice, answer_result, turns)
            # answer_data["start_nodes"] -> [{"id": "dog", "name": "dog", "weight": 1.0}]
        """
        # Starting nodes, with their printable names.
        start_nodes = []
        for node_key in search_result["start_nodes"]:
            start_nodes.append({
                "id": node_key,
                "name": graph["nodes"][node_key]["name"],
                "weight": search_result["start_nodes"][node_key],
            })

        # Best nodes after PageRank.
        top_nodes = []
        for node_key, node_score in search_result["top_nodes"]:
            top_nodes.append({"id": node_key, "name": graph["nodes"][node_key]["name"], "score": node_score})

        # Picked notes, with the node keys they mention (to light them up on click).
        picked_notes = []
        for picked_note in search_result["picked_notes"]:
            node_ids = []
            for mention in picked_note["mentions"]:
                node_key = self._make_node_key(mention)
                if node_key in graph["nodes"] and node_key not in node_ids:
                    node_ids.append(node_key)
            picked_notes.append({
                "rank": picked_note["rank"],
                "turn_number": picked_note["turn_number"],
                "status": picked_note.get("status", "current"),
                "text": picked_note["text"],
                "node_ids": node_ids,
            })

        # Turns read, each marked as opened or added by the window.
        turns_by_number = {}
        for turn in turns:
            turns_by_number[turn["turn_number"]] = turn
        read_turns = []
        for turn_number in turn_choice["read_turns"]:
            turn = turns_by_number[turn_number]
            read_turns.append({
                "turn_number": turn_number,
                "speaker": turn["speaker"],
                "text": turn["text"],
                "opened": turn_number in turn_choice["opened_turns"],
            })

        answer_data = {
            "question": answer_result["question"],
            "answer": answer_result["answer"],
            "model_name": answer_result["model_name"],
            "used_fallback": search_result["used_fallback"],
            "start_nodes": start_nodes,
            "top_nodes": top_nodes,
            "picked_notes": picked_notes,
            "mode": turn_choice["mode"],
            "window_size": turn_choice["window_size"],
            "read_turns": read_turns,
        }
        self._print("_make_answer_data", f"{len(picked_notes)} notes, {len(read_turns)} turns for the side panel")
        return answer_data

    def _build_answer_html(self, title, node_items, link_items, notes_by_node, answer_data):
        """Fill the answer-path page template.

        Args:
            title (str): The page title.
            node_items (list of dict): The marked dots.
            link_items (list of dict): The marked lines.
            notes_by_node (dict): From GraphPicture._make_notes_by_node.
            answer_data (dict): From _make_answer_data.

        Returns:
            str: The full HTML page.

        Example:
            html_text = self._build_answer_html("Answer path: ...", node_items, link_items, notes_by_node, answer_data)
        """
        html_text = ANSWER_PATH_HTML_TEMPLATE
        html_text = html_text.replace("__TITLE__", self._escape_html_text(title))
        html_text = html_text.replace("__NODES_JSON__", self._to_safe_json(node_items))
        html_text = html_text.replace("__LINKS_JSON__", self._to_safe_json(link_items))
        html_text = html_text.replace("__NOTES_JSON__", self._to_safe_json(notes_by_node))
        html_text = html_text.replace("__ANSWER_JSON__", self._to_safe_json(answer_data))

        self._print("_build_answer_html", f"page is {len(html_text):,} characters long")
        return html_text
