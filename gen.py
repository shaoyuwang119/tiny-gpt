from gpt import GPT

model = GPT.load('models/hp1.pt')
model.print_details()
# model.fit("hp.txt", max_iters=1, batch_size=64, eval_interval=1, eval_iters=10)

# prompt = input("Prompt: ") or "\n"
model.generate("\n", max_new_tokens=1000)
