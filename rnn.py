train_data = {
    'good': True,
    'great': True,
    'awesome': True,
    'amazing': True,
    'excellent': True,
    'nice': True,
    'love': True,
    'happy': True,
    'wonderful': True,
    'fantastic': True,
    'bad': False,
    'terrible': False,
    'awful': False,
    'horrible': False,
    'worst': False,
    'hate': False,
    'sad': False,
    'poor': False,
    'boring': False,
    'disappointing': False,
    'not good': False,
    'not great': False,
    'not awesome': False,
    'not amazing': False,
    'not happy': False,
    'not bad': True,
    'not terrible': True,
    'not awful': True,
    'not sad': True,
    'very good': True,
    'very great': True,
    'very awesome': True,
    'very happy': True,
    'really good': True,
    'really nice': True,
    'very bad': False,
    'very terrible': False,
    'very sad': False,
    'really bad': False,
    'really awful': False,
    'i am happy': True,
    'i am good': True,
    'i feel good': True,
    'i feel happy': True,
    'i feel amazing': True,
    'i love this': True,
    'this is good': True,
    'this is amazing': True,
    'this movie is great': True,
    'this food is awesome': True,
    'today is wonderful': True,
    'i am sad': False,
    'i am bad': False,
    'i feel bad': False,
    'i feel sad': False,
    'i hate this': False,
    'this is terrible': False,
    'this movie is awful': False,
    'this food is bad': False,
    'today is horrible': False,
    'i am not happy': False,
    'i am not good': False,
    'i feel not good': False,
    'this is not great': False,
    'i am not bad': True,
    'i feel not bad': True,
    'this is not terrible': True,
    'i am very happy': True,
    'i am very good': True,
    'i feel very good': True,
    'this is very awesome': True,
    'this movie is very good': True,
    'i am very sad': False,
    'i am very bad': False,
    'i feel very bad': False,
    'this movie is very terrible': False,
    'the movie was amazing': True,
    'the movie was fantastic': True,
    'the movie was horrible': False,
    'the movie was boring': False,
    'the food tastes great': True,
    'the food tastes awful': False,
    'the service is excellent': True,
    'the service is terrible': False,
    'i enjoyed this movie': True,
    'i disliked this movie': False,
    'this made me happy': True,
    'this made me sad': False,
    'i am feeling wonderful': True,
    'i am feeling horrible': False,
    'life is good': True,
    'life is bad': False,
    'everything is awesome': True,
    'everything is terrible': False,
    'the experience was great': True,
    'the experience was awful': False
}

test_data = {
    'this is happy': True,
    'i am good': True,
    'this is not good': False,
    'i am not bad': True,
    'this is not happy': False,
    'i am not sad': True,
    'this is very good': True,
    'i am very bad': False,
    'this is good not bad': True,
    'i am bad not good': False
}

import numpy as np 
from numpy.random import randn
import random

vocabulary = set()
for text in train_data.keys():
    for word in text.split(' '):
        vocabulary.add(word)
vocabulary = list(vocabulary)
vocabulary.append("<UNK>")

vocabulary_size = len(vocabulary)
word_to_idx = {}
idx_to_word = {}

for i, word in enumerate(vocabulary):
    word_to_idx[word] = i
    idx_to_word[i] = word
    
def create_inputs(text):
    inputs = []
    for word in text.lower().split(' '):
        vector = np.zeros((vocabulary_size,1))
        idx = word_to_idx.get(word, word_to_idx["<UNK>"])
        vector[idx] = 1
        inputs.append(vector)
    return inputs

def softmax(z):
    exp = np.exp(z-np.max(z))
    return exp / np.sum(exp)
    
class RNN:
    def __init__(self, input_size, output_size, hidden_size=16):
        self.wxh = randn(hidden_size, input_size) * 0.01
        self.whh = randn(hidden_size, hidden_size) * 0.01
        self.why = randn(output_size, hidden_size) * 0.01
        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((output_size, 1))
        
    def forward(self, input):
        h = np.zeros((self.whh.shape[0], 1))
        self.last_inputs = input
        self.last_hiddenState = {0:h}
        for i, x in enumerate(input):
            h = np.tanh(self.wxh@x + self.whh@h + self.bh)
            self.last_hiddenState[i+1] = h 
        y = self.why@h + self.by
        return y 
    
    def bptt(self, dy, alpha=2e-3):
        n = len(self.last_inputs)
        dwhy = dy @ self.last_hiddenState[n].T
        dby = dy
        dh = self.why.T @ dy
        dbh = np.zeros((self.bh.shape))
        dwhh = np.zeros((self.whh.shape))
        dwxh = np.zeros((self.wxh.shape))
        
        for t in reversed(range(n)):
            dz = (1-self.last_hiddenState[t+1]**2) * dh
            dbh += dz
            dwhh += dz @ self.last_hiddenState[t].T
            dwxh += dz @ self.last_inputs[t].T
            dh = self.whh.T @ dz
        
        for d in [dwxh, dwhh, dwhy, dbh, dby]:
            np.clip(d, -1, 1, out=d)
        self.wxh -= alpha * dwxh
        self.whh -= alpha * dwhh
        self.why -= alpha * dwhy
        self.bh -= alpha * dbh
        self.by -= alpha * dby
        
rnn = RNN(vocabulary_size, 2)

def processData(data, backprop=True):
    items = list(data.items())
    random.shuffle(items)
    loss = 0
    num_correct = 0
    for x, y in items:
        inputs = create_inputs(x)
        target = int(y)
        out = rnn.forward(inputs)
        probs = softmax(out)
        loss -= np.log(probs[target][0])
        num_correct += int(np.argmax(probs) == target)
        if backprop:
            d_L_d_y = probs.copy()
            d_L_d_y[target] -= 1
            rnn.bptt(d_L_d_y)
    return (float(loss / len(data)), num_correct / len(data))

for epoch in range(1000):
    train_loss, train_acc = processData(train_data)
    test_loss, test_acc = processData(test_data,backprop=False)
    
print(f"Train Accuracy: {train_acc:.3f}")
print(f"Test Accuracy: {test_acc:.3f}")

while True:
    text = input("\nEnter sentence: ")
    inputs = create_inputs(text)
    out = rnn.forward(inputs)
    probs = softmax(out)
    print("\nNegative:", probs[0][0])
    print("Positive:", probs[1][0])
    if np.argmax(probs) == 1:
        print("Prediction: POSITIVE")
    else:
        print("Prediction: NEGATIVE")