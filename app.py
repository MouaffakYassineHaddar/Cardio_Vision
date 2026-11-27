#from orchestrator.graph import MultiAgentOrchestrator
from orchestrator.langgraph_orchestrator import LangGraphOrchestrator 

def run_cli():
    orchestrator = LangGraphOrchestrator()

    print("ECG Multi-Agent CLI")
    print("Tape 'exit' pour quitter.")

    while True:
        question = input("\\nQuestion > ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            break

        result = orchestrator.run(question)

        print("\\nRéponse finale :")
        print(result["final_answer"])


if __name__ == "__main__":
    run_cli()
