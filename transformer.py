from __future__ import unicode_literals, print_function, division
from lang_io import Lang, prepareData
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F

import numpy as np
from torch.utils.data import TensorDataset, DataLoader, RandomSampler


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_dim = 64, model_size=512, heads=8):
        super(MultiHeadAttention, self).__init__()
        self.dk = hidden_dim
        self.d_model = model_size
        self.hidden_dim = hidden_dim
        self.heads = heads #h
        self.output_size = self.heads * self.d_model * self.heads

        self.query_nn = nn.Linear(self.d_model,self.dk)
        self.key_nn = nn.Linear(self.d_model,self.dk)
        self.value_nn = nn.Linear(self.d_model,self.dk)
        self.layer = [self.query_nn,self. key_nn, self.value_nn]
        self.norm_factor = torch.sqrt(self.dk)
        self.output_layer = nn.Linear(self.concatenated, self.output_size)

    def SDPAttention(self, q, k, v):
        return nn.Softmax(torch.dot(q, k.T)/self.norm_factor) * v # self.heads = sqrt(d_k)

    def single_layer(self, q, k, v):
        return self.SDPAttention(self.layer[0](q), self.layer[1](k), self.layer[2](v))

    def forward(self, query, key, value):
        attention_layers = []
        for i in range(self.n_layers):
            attention_layers.append(self.single_layer(query, key, value))
        concatenated = torch.concat(attention_layers)
        return self.output_layer(concatenated)


class FeedForwardLayer(nn.Module):
    def __init__(self, hidden_dim=64, output_size=512):
        super(FeedForwardLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.output_size=output_size
        self.input_layer = nn.Linear(hidden_dim)
        self.output_layer = nn.Linear(output_size)

    def forward(self, input):
        layer = self.input_layer(input)
        activate = nn.ReLU(layer)
        return self.output_layer(activate)


class Transformer(nn.Module):
    def __init__(self, hidden_dim = 64, model_size=512, heads=8):
        super(Transformer, self).__init__()
        self.dk = hidden_dim
        self.d_model = model_size
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.n_encoder_layers = 6
        self.n_decoder_layers = 6
        self.output_size = self.n_layers * self.d_model * self.n_decoder_layers

        self.encoders = [Encoder(self.hidden_dim,self.d_model,self.heads) for i in range(self.n_encoder_layers)]
        self.decoders = [Decoder(self.hidden_dim,self.d_model,self.heads) for i in range(self.n_decoder_layers)]
        self.output_layer = nn.Linear(self.output_size)

    def forward(self, inputs, outputs):
        outputs = []
        for i in range(self.n_encoder_layers):
            residual = self.encoders[i].forward(inputs)
            outputs.append(self.decoders[i].forward(inputs, residual))
        return nn.Softmax(self.output_layer(outputs))


class Encoder(nn.Module):
    def __init__(self, hidden_dim = 64, model_size=512, heads=8):
        super(Encoder, self).__init__()
        self.dk = hidden_dim
        self.d_model = model_size
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.MHALayer = MultiHeadAttention(self.dk, self.d_model,self.heads)
        self.FeedForward = FeedForwardLayer(self.hidden_dim,output_size=self.d_model)

    def prepareInputEmbedding(self, inputs):
        evens_inds = torch.where(torch.linspace(0, inputs.size, inputs.size,dtype=int)%2==0)[0]
        evens = inputs[~evens_inds] = torch.nan
        odds = inputs[evens_inds] = torch.nan
        input_embedding = (torch.sqrt(self.hidden_dim) * inputs) + \
            torch.nan_to_num(PEsin(evens)) + torch.nan_to_num(PEcos(odds))
        return input_embedding

    def forward(self, inputs):
        input_embedding = self.prepareInputEmbedding(inputs)
        query, key, value = input_embedding
        mha_output = self.MHALayer.forward(query, key, value)
        intermediate = nn.LayerNorm(input_embedding + mha_output)
        output_layer = self.FeedForward.forward(intermediate)
        return nn.LayerNorm(intermediate + output_layer)


class Decoder(nn.Module):
    def __init__(self, hidden_dim = 64, model_size=512, heads=8):
        super(Decoder, self).__init__()
        self.dk = hidden_dim
        self.d_model = model_size
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.MHALayer = MultiHeadAttention(self.dk, self.d_model,self.heads)
        self.ResidualLayer = MultiHeadAttention(self.dk, self.d_model,self.heads)
        self.FeedForward = FeedForwardLayer(self.hidden_dim,output_size=self.d_model)

    def prepareInputEmbedding(self, inputs):
        evens_inds = torch.where(torch.linspace(0, inputs.size, inputs.size,dtype=int)%2==0)[0]
        evens = inputs[~evens_inds] = torch.nan
        odds = inputs[evens_inds] = torch.nan
        input_embedding = (torch.sqrt(self.hidden_dim) * inputs) +\
            torch.nan_to_num(PEsin(evens)) + torch.nan_to_num(PEcos(odds))
        return input_embedding

    def forward(self, inputs, transformed_input):
        output_embedding = self.prepareInputEmbedding(inputs)
        query, key, value = output_embedding
        layer = self.MHALayer.forward(query, key, value)
        redidual_input = nn.LayerNorm(layer + output_embedding)
        residual_layer = self.ResidualLayer.forward(transformed_input, transformed_input, redidual_input)
        feed_forward_input = nn.LayerNorm(residual_layer + redidual_input)
        feed_forward = self.FeedForward.forward(feed_forward_input)
        return nn.LayerNorm(feed_forward_input + feed_forward)


def PEsin(x, d_model=512): #2i
     # read in?
    i = torch.where(x != torch.nan)[0]
    return torch.sin(x/torch.pow(10000,2*i/d_model))


def PEcos(x,d_model=512): # 2i+1
    i = torch.where(x != torch.nan)[0]
    return torch.cos(x/torch.pow(10000,2*i/d_model))
