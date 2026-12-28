from gpt import GPT

DATA = 'tiny.txt'

model = GPT.load('models/shakespeare.pt')
# model = GPT.from_file(DATA)

print("loaded model")

model.fit(DATA, max_iters=10000, batch_size=64, max_lr=1e-3,
          eval_interval=1, eval_iters=10)

model.save('model1.pt')
