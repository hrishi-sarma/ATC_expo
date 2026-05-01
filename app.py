from flask import Flask, request, Response, send_from_directory
from flask_cors import CORS
import json
import queue
import threading
from langchain_core.messages import HumanMessage
from langchain_core.callbacks.base import BaseCallbackHandler
import main as atc

app = Flask(__name__, static_folder=".")
CORS(app)

# Thread-local storage to hold the active streaming handler per request thread
_local = threading.local()


def get_active_handler():
    return getattr(_local, "streaming_handler", None)


class StreamingCallbackHandler(BaseCallbackHandler):
    def __init__(self, q: queue.Queue):
        self.q = q

    def _put(self, data: dict):
        self.q.put(json.dumps(data))

    def on_llm_start(self, serialized, prompts, **kwargs):
        name = serialized.get("name", "LLM")
        run_id = str(kwargs.get("run_id", ""))
        self._put({"type": "thinking_start", "name": name, "run_id": run_id})

    def on_llm_new_token(self, token: str, **kwargs):
        self._put({"type": "thinking_token", "token": token})

    def on_llm_end(self, response, **kwargs):
        self._put({"type": "thinking_end"})

    def on_tool_start(self, serialized, input_str, **kwargs):
        name = serialized.get("name", "tool")
        self._put({"type": "tool_start", "name": name, "input": str(input_str)})

    def on_tool_end(self, output, **kwargs):
        self._put({"type": "tool_end", "output": str(output)[:600]})

    def on_tool_error(self, error, **kwargs):
        self._put({"type": "tool_error", "error": str(error)})

    def on_chain_start(self, serialized, inputs, **kwargs):
        name = serialized.get("name", "")
        if name:
            self._put({"type": "chain_start", "name": name})

    def on_chain_end(self, outputs, **kwargs):
        self._put({"type": "chain_end"})


def make_sub_agent_config(thread_id: str) -> dict:
    """Build a config that includes langfuse + the current request's streaming handler."""
    handler = get_active_handler()
    callbacks = [atc.langfuse_handler]
    if handler:
        callbacks.append(handler)
    return {
        "configurable": {"thread_id": thread_id},
        "callbacks": callbacks
    }


def patch_sub_agent_tools():
    """
    Monkey-patch the supervisor's sub-agent tool .func so they forward
    the active streaming handler into g_agent / a_agent / p_agent invocations.
    """
    for tool_obj in atc.supervisor_tools:
        name = tool_obj.name

        if name == "ground_traffic_control_safety_analysis":
            def _ground(query):
                config = make_sub_agent_config("ground_thread")
                result = atc.g_agent.invoke({"messages": [HumanMessage(content=query)]}, config)
                return result["messages"][-1].content
            tool_obj.func = _ground

        elif name == "air_traffic_control_safety_analysis":
            def _air(query):
                config = make_sub_agent_config("air_thread")
                result = atc.a_agent.invoke({"messages": [HumanMessage(content=query)]}, config)
                return result["messages"][-1].content
            tool_obj.func = _air

        elif name == "traffic_pattern_analysis":
            def _pattern(query):
                config = make_sub_agent_config("pattern_thread")
                result = atc.p_agent.invoke({"messages": [HumanMessage(content=query)]}, config)
                return result["messages"][-1].content
            tool_obj.func = _pattern


patch_sub_agent_tools()


@app.route("/stream", methods=["GET"])
def stream():
    user_message = request.args.get("message", "")
    thread_id = request.args.get("thread_id", "web_thread")

    if not user_message:
        return Response(
            "data: " + json.dumps({"type": "error", "message": "No message"}) + "\n\n",
            mimetype="text/event-stream"
        )

    q = queue.Queue()
    streaming_handler = StreamingCallbackHandler(q)

    def run_agent():
        _local.streaming_handler = streaming_handler
        try:
            config = {
                "configurable": {"thread_id": thread_id},
                "callbacks": [atc.langfuse_handler, streaming_handler]
            }
            result = atc.s_agent.invoke({"messages": [HumanMessage(content=user_message)]}, config)
            final = result["messages"][-1].content
            q.put(json.dumps({"type": "final", "content": final}))
        except Exception as e:
            q.put(json.dumps({"type": "error", "message": str(e)}))
        finally:
            _local.streaming_handler = None
            q.put(None)

    threading.Thread(target=run_agent, daemon=True).start()

    def generate():
        while True:
            item = q.get()
            if item is None:
                yield "data: " + json.dumps({"type": "done"}) + "\n\n"
                break
            yield "data: " + item + "\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True)