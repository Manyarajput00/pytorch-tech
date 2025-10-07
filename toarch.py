import torch

# Check if CUDA (GPU) is available
if torch.cuda.is_available():
    print("✅ GPU is available!")
    print("Number of GPUs:", torch.cuda.device_count())
    print("Current GPU:", torch.cuda.get_device_name(0))
else:
    print("❌ GPU not available, using CPU.")


# Create tensors
x = torch.tensor([1, 2, 3])
y = torch.tensor([4, 5, 6])

print("Addition:", x + y)                # element-wise addition
print("Subtraction:", x - y)             # element-wise subtraction
print("Multiplication:", x * y)          # element-wise multiplication
print("Division:", x / y)                # element-wise division
print("Dot product:", torch.dot(x, y))   # dot product
print("Power:", x ** 2)                  # element-wise power
print("Sum:", x.sum())                   # sum of elements
print("Mean:", x.float().mean())         # mean (convert to float for mean)
print("Max:", x.max())                   # max element
print("Min:", x.min())                   # min element
print("Shape:", x.shape)                 # shape of tensor

# Random tensor (like NumPy random)
rand = torch.rand(2, 3)
print("Random tensor:\n", rand)

# requires_grad=True → track computations
x = torch.tensor(2.0, requires_grad=True)

y = x ** 3  # y = x³

y.backward()  # compute dy/dx

print(x.grad)  # derivative of x³ at x=2 → 12


import torch
import torch.nn as nn
import torch.optim as optim

# Data
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
Y = torch.tensor([[2.0], [4.0], [6.0], [8.0]])

# Model: Linear Regression (y = wx + b)
model = nn.Linear(1, 1)

# Loss & Optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Training loop
for epoch in range(100):
    y_pred = model(X)              # forward
    loss = criterion(y_pred, Y)    # loss
    optimizer.zero_grad()          # clear old gradients
    loss.backward()                # backprop
    optimizer.step()               # update weights
    
    if epoch % 10 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item()}')

# Test
print(model(torch.tensor([[5.0]])))  # should be close to 10



# define in the story manner
# Perfect! 🌟
# So here’s what I’ll do as your online tutor 👩‍🏫:

# I’ll first read and understand everything inside your file toarch.py.

# Then I’ll explain what each line does (like a story, step by step).

# I’ll also teach you the related PyTorch and AI/ML concepts in the simplest way possible — as if you’re a 5-year-old just starting to learn how smart computers think 🧠💡.

# Let’s start!
# Please wait a few seconds while I open and analyse your file carefully.

# Awesome! 🎉
# Your file toarch.py is a mini PyTorch playground — it teaches the basics of how computers “learn” and “do math” using PyTorch 🧠🔥

# Let’s go step by step, like you’re 5 years old 👶

# 🧩 1. What’s PyTorch?

# Imagine you have a super-smart robot friend named Torch 🤖.
# He can do math super fast and can even learn from mistakes!

# To talk to him, we write:

# import torch

# This means: “Hey Torch, I want to use your brain!”

# ⚙️ 2. Checking GPU

# A GPU is like a super-fast helper that can do many math problems at once.
# This part checks if that helper is available:

# if torch.cuda.is_available():
#     print("✅ GPU is available!")
# else:
#     print("❌ GPU not available, using CPU.")


# If you see ✅ → your robot has a turbo booster!
# If ❌ → it will still work fine, just a bit slower.

# 🔢 3. Tensors = Super Math Boxes

# Tensors are like boxes that hold numbers.
# For example:

# x = torch.tensor([1, 2, 3])
# y = torch.tensor([4, 5, 6])


# x = [1, 2, 3]
# y = [4, 5, 6]

# These boxes can do cool tricks:

# x + y → [5, 7, 9]
# x - y → [-3, -3, -3]
# x * y → [4, 10, 18]
# x / y → [0.25, 0.4, 0.5]


# and even:

# torch.dot(x, y) → (1×4 + 2×5 + 3×6) = 32


# So Torch can do math magic inside these boxes.

# 🎲 4. Random Tensors
# rand = torch.rand(2, 3)

# This means:
# “Hey Torch, make a 2-row, 3-column box full of random numbers between 0 and 1.”

# 🧠 5. Autograd – Teaching Torch to Learn

# This is the heart of PyTorch ❤️ — it can learn by itself.

# Example:

# x = torch.tensor(2.0, requires_grad=True)
# y = x ** 3
# y.backward()
# print(x.grad)


# 👉 requires_grad=True means: “Torch, please remember how this number was made.”

# Then y = x³ means y = 2³ = 8
# y.backward() asks Torch: “What’s the slope (derivative) of this?”
# Torch says: 3×2² = 12

# That’s how it learns — by finding how each number affects the final answer.

# 🧮 6. Linear Regression Model

# Now Torch becomes a tiny AI student 🧑‍🎓

# We give it data:

# X = [[1], [2], [3], [4]]
# Y = [[2], [4], [6], [8]]


# It’s trying to learn this simple rule:

# y = 2x

# We build a model:

# model = nn.Linear(1, 1)


# That means: “Torch, make a mini brain with 1 input and 1 output neuron.”

# Then we tell it how to measure its mistakes (loss):

# criterion = nn.MSELoss()


# and how to fix them (optimizer):

# optimizer = optim.SGD(model.parameters(), lr=0.01)


# (lr = learning rate = how big the learning steps are)

# 🔁 7. Training Loop

# This is how Torch “learns”:

# for epoch in range(100):
#     y_pred = model(X)
#     loss = criterion(y_pred, Y)
#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()


# y_pred = what the model thinks

# loss = how wrong it was

# .backward() = learn from mistakes

# .step() = fix its internal math weights

# After many tries (epochs), it learns to predict y ≈ 2x!

# 🧪 8. Testing

# Finally:

# print(model(torch.tensor([[5.0]])))


# Torch now guesses what 5×2 should be…
# ✅ It should print something close to 10 🎯

# 🧠 Summary (like a bedtime story)

# Tensors = boxes for numbers

# Autograd = brain that learns from mistakes

# Model = little math robot

# Training = teaching it again and again

# GPU = superpower chip that makes learning faster

# Would you like me to now make a visual diagram (like a cartoon flow) showing how this whole “learning process” happens — from tensors → autograd → model → prediction?
# It’ll help you see what’s going on 👀