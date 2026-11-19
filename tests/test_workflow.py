
from graph.workflow import ask_juet

response = ask_juet(
    question="When does the odd semester start?",
    semester="odd",
    audience="students"
)

print("\nANSWER:")
print(response["answer"])

print("\nSOURCES:")
for source in response["sources"]:
    print(source)
