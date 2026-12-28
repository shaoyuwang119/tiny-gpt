from gpt import GPT

model = GPT.load('hpOpt.pt')

prompt = input("Prompt: ") or "\n"
model.generate(prompt, max_new_tokens=1000, temp=.7)
