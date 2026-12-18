#  api layer
# graph starts and runs the nodes in order, saving the state after each step
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src import config
from src.nodes import fetch, image, prompt, review, styles, tags,vibe   # import MODULES
from src.state import State


def route_after_fetch(state):
    if state["tracks"]:          # a non-empty list counts as True
        return "has_tracks"
    return "empty"

def route_after_review(state):
    if state["approved"]:
        return "approved"
    if state["attempt"] < config.MAX_ATTEMPTS:
        return "retry"
    return "give_up"

def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("prompt", prompt.build_prompt)
    g.add_node("fetch", fetch.fetch_tracks)
    g.add_node("vibe", vibe.analyze_vibe)
    g.add_node("styles", styles.retrieve_styles)
    g.add_node("cover", image.generate_cover)
    g.add_node("review", review.human_review)
    g.add_node("save_final", review.save_final)
    g.add_node("give_up", review.give_up)
    g.add_node("tags", tags.lookup_tags)
    g.add_edge(START, "fetch")
    g.add_conditional_edges("fetch", route_after_fetch,
                            {"has_tracks": "tags", "empty": END})    # CHANGED: was "vibe"
    g.add_edge("tags", "vibe")  
    g.add_edge("vibe", "styles")  
    g.add_edge("styles", "prompt")
    g.add_edge("prompt", "cover")
    g.add_edge("cover", "review")
    g.add_conditional_edges("review", route_after_review,
                            {"approved": "save_final",
                             "retry": "prompt",          # ← the LOOP: back to build_prompt
                             "give_up": "give_up"})
    g.add_edge("save_final", END)
    g.add_edge("give_up", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def pending_review(graph, config_):
    """If the graph is paused at review, return the interrupt info; otherwise None."""
    snap = graph.get_state(config_)
    for task in snap.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None