from __future__ import unicode_literals, print_function, division
from lang_io import Lang, prepareData
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F

import numpy as np
from torch.utils.data import TensorDataset, DataLoader, RandomSampler


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super(MultiHeadAttention, self).__init__()
        self.dk = torch.dim(self.key)
        self.d_model = 512
        self.hidden_dim = 64
        self.n_layers = 8 #h, sqrt(d_model)
        self.output_size = self.n_layers * self.hidden_dim * self.n_layers

    def layer(self):
        query_nn = nn.Linear(self.query,self.hidden_dim)
        key_nn = nn.Linear(self.key,self.hidden_dim)
        value_nn = nn.Linear(self.value,self.hidden_dim)
        return query_nn, key_nn, value_nn

    def SDPAttention(self, q, k, v):
        return nn.Softmax(torch.dot(q, k.T)/self.n_layers) * v # self.n_layers = sqrt(d_k)

    def single_layer(self, layers):
        l = self.layer()
        return self.SDPAttention(l[0], l[1], l[2])

    def forward(self, query, key, value):
        xs = torch.zeros(self.n_layers, self.value.shape) # TODO check shape
        attention_layers = torch.map(self.single_layer, xs)
        concatenated = torch.concat(attention_layers)
        return nn.Linear(concatenated, self.output_size)


class FeedForwardLayer(nn.Module):
    def __init__(self, input):
        super(FeedForwardLayer, self).__init__()
        self.input = input

    def forward(self):
        layer = nn.Linear(input)
        activate = nn.ReLU(layer)
        return nn.Linear(activate)


class Transformer(nn.Module):
    def __init__(self):
        super(Transformer, self).__init__()
        self.hidden_dim = 512
        self.n_encoder_layers = 6
        self.n_decoder_layers = 6

    def EncoderLayer(self, input_embedding):
        query, key, value = input_embedding
        input_layer = MultiHeadAttention(query, key, value).forward()
        output_layer = FeedForwardLayer(nn.LayerNorm(input_layer + input_embedding)).forward()
        return nn.LayerNorm(input_layer + output_layer)

    def DecoderLayer(self, output_embedding, transformed_input):
        query, key, value = output_embedding
        layer = MultiHeadAttention(query, key, value).forward()
        residual_layer = MultiHeadAttention(transformed_input, transformed_input, nn.LayerNorm(layer + output_embedding)).forward()
        feed_forward_input = nn.LayerNorm(residual_layer + output_embedding)
        feed_forward = FeedForwardLayer(feed_forward_input)
        return nn.Softmax(nn.Linear(nn.LayerNorm(feed_forward_input + feed_forward), self.hidden_dim))


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.hidden_dim = 512
        self.n_encoder_layers = 6

        self.MHALayer = MultiHeadAttention(query, key, value)
        output_layer = FeedForwardLayer(nn.LayerNorm(input_layer + input_embedding)).forward()

    def prepareInputEmbedding(self, inputs):
        evens_inds = np.where(np.linspace(0, inputs.size, inputs.size,dtype=int)%2==0)[0]
        evens = inputs[~evens_inds] = np.nan
        odds = inputs[evens_inds] = np.nan
        input_embedding = (torch.sqrt(self.hidden_dim) * inputs) + np.nan_to_num(PEsin(evens)) + np.nan_to_num(PEcos(odds))
        return input_embedding

    def forward(self, inputs):
        input_embedding = self.prepareInputEmbedding(inputs)
        query, key, value = input_embedding

        return nn.LayerNorm(input_layer + output_layer)

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.hidden_dim = 512
        self.sqrt_dmodel = 8
        self.n_decoder_layers = 6

    def prepareInputEmbedding(self, inputs):
        evens_inds = np.where(np.linspace(0, inputs.size, inputs.size,dtype=int)%2==0)[0]
        evens = inputs[~evens_inds] = np.nan
        odds = inputs[evens_inds] = np.nan
        input_embedding = (torch.sqrt(self.hidden_dim) * inputs) + np.nan_to_num(PEsin(evens)) + np.nan_to_num(PEcos(odds))
        return input_embedding

    def forward(self,inputs, transformed_input):
        output_embedding = self.prepareInputEmbedding(inputs)
        query, key, value = output_embedding

        layer = MultiHeadAttention(query, key, value).forward()
        redidual_input = nn.LayerNorm(layer + output_embedding)
        residual_layer = MultiHeadAttention(self.transformed_input, self.transformed_input, redidual_input).forward()
        feed_forward_input = nn.LayerNorm(residual_layer + redidual_input)
        feed_forward = FeedForwardLayer(feed_forward_input)
        return nn.Softmax(nn.Linear(nn.LayerNorm(feed_forward_input + feed_forward), self.hidden_dim))


def PEsin(x): #2i
    d_model = 512 # read in?
    i = np.where(x != np.nan)[0]
    return torch.sin(x/torch.pow(10000,2*i/d_model))


def PEcos(x): # 2i+1
    d_model = 512
    i = np.where(x != np.nan)[0]
    return torch.cos(x/torch.pow(10000,2*i/d_model))
