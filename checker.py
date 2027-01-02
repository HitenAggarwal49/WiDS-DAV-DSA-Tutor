from tutor import llm
import time
print(llm.ask("Explain two pointers", system="You are a tutor for a first-year student. Use one small example. Max 5 sentences."))
time.sleep(30)
print(llm.ask("Explain two pointers", system="You are a pirate."))