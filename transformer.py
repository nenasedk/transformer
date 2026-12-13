from __future__ import unicode_literals, print_function, division
from lang_io import Lang, prepareData
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F

import numpy as np
from torch.utils.data import TensorDataset, DataLoader, RandomSampler


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_dim = 64, model_size=512, heads=8, mask = None):
        super(MultiHeadAttention, self).__init__()
        self.dk = hidden_dim
        self.d_model = model_size
        self.hidden_dim = hidden_dim
        self.heads = heads #h
        self.output_size = self.hidden_dim * self.d_model * self.heads
        self.mask = mask

        layers = [self.create_single_layer() for i in range(self.heads)]
        queries = nn.ModuleList([q[0] for q in layers])
        keys = nn.ModuleList([k[1] for k in layers])
        values = nn.ModuleList([v[2] for v in layers])
        self.layers = [queries, keys, values]
        self.norm_factor = np.sqrt(self.dk)
        self.output_layer = nn.Linear(self.d_model, self.output_size)
        self.softmax = nn.Softmax(2)

    def SDPAttention(self, q, k, v):
        if self.mask is not None:
            return self.softmax((q @ torch.swapaxes(k, 1, 2))/self.norm_factor) @ v
        else:
            scores = (q @ torch.swapaxes(k, 1, 2))/self.norm_factor
            scores.masked_fill(~self.mask, float('-inf'))
            return self.softmax(scores) @ v

    def create_single_layer(self):
        query_nn = nn.Linear(self.d_model,self.dk)
        key_nn = nn.Linear(self.d_model,self.dk)
        value_nn = nn.Linear(self.d_model,self.dk)
        return query_nn, key_nn, value_nn

    def forward(self, query, key, value):
        attention_layers = []
        for i in range(self.heads):
            attention_layers.append([self.layers[0][i](query),
                                    self.layers[1][i](key),
                                    self.layers[2][i](value)])
        concatenated = torch.concat(attention_layers, dim=2)
        return self.output_layer(concatenated)


class FeedForwardLayer(nn.Module):
    def __init__(self, hidden_dim=64, output_size=512, inner_width=2048):
        super(FeedForwardLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.output_size=output_size
        self.dff=inner_width
        self.input_layer = nn.Linear(self.output_size, self.dff)
        self.output_layer = nn.Linear(self.dff,output_size)
        self.activation = nn.ReLU()

    def forward(self, inputs):
        layer = self.input_layer(inputs)
        activate = self.activation(layer)
        return self.output_layer(activate)


class Transformer(nn.Module):
    def __init__(self, hidden_dim = 64, model_size=512, heads=8):
        super(Transformer, self).__init__()
        self.dk = hidden_dim
        self.sqrt_hidden = np.sqrt(hidden_dim)
        self.d_model = model_size
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.n_encoder_layers = 6
        self.n_decoder_layers = 6
        self.output_size = self.heads * self.d_model * self.n_decoder_layers

        self.encoders = nn.ModuleList([Encoder(self.hidden_dim,self.d_model,self.heads) for i in range(self.n_encoder_layers)])
        self.decoders = nn.ModuleList([Decoder(self.hidden_dim,self.d_model,self.heads) for i in range(self.n_decoder_layers)])
        self.output_layer = nn.Linear(self.d_model, self.output_size)
        self.softmax = nn.Softmax()

    def prepareInputEmbedding(self, inputs):
        input_positions = torch.linspace(0, inputs.size, inputs.size,dtype=int)
        evens_inds = torch.where(input_positions%2==0)[0]
        evens = input_positions[~evens_inds] * torch.nan
        odds = input_positions[evens_inds] * torch.nan
        input_embedding = (self.sqrt_hidden * inputs) + \
            torch.nan_to_num(PEsin(evens)) + torch.nan_to_num(PEcos(odds))
        return input_embedding

    def forward(self, inputs, outputs):
        input_embedding = self.prepareInputEmbedding(inputs)
        output_embedding = self.prepareInputEmbedding(outputs)
        encoder_outputs = [input_embedding]
        prev_dec = [output_embedding]

        T = 4
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))   # True = allowed

        for i in range(1,self.n_encoder_layers):
            encoder_outputs.append(input_embedding)

        for i in range(1,self.n_decoder_layers):
            prev_dec.append(self.decoders[i-1].forward(prev_dec[i], encoder_outputs[-1]))

        return self.softmax(self.output_layer(prev_dec[-1]))


class Encoder(nn.Module):
    def __init__(self, hidden_dim = 64, model_size=512, heads=8):
        super(Encoder, self).__init__()
        self.dk = hidden_dim
        self.d_model = model_size
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.MHALayer = MultiHeadAttention(self.dk, self.d_model,self.heads)
        self.FeedForward = FeedForwardLayer(self.hidden_dim,output_size=self.d_model)
        self.IntLayerNorm = nn.LayerNorm(self.d_model)
        self.OutLayerNorm = nn.LayerNorm(self.d_model)


    def forward(self, input_embedding):
        query = key = value = input_embedding
        mha_output = self.MHALayer.forward(query, key, value)
        intermediate = self.IntLayerNorm(input_embedding + mha_output)
        output_layer = self.FeedForward.forward(intermediate)
        return self.OutLayerNorm(intermediate + output_layer)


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
        self.IntLayerNorm = nn.LayerNorm(self.d_model)
        self.ResLayerNorm = nn.LayerNorm(self.d_model)
        self.OutLayerNorm = nn.LayerNorm(self.d_model)

    def forward(self, output_embedding, transformed_input):
        query = key = value = output_embedding
        layer = self.MHALayer.forward(query, key, value)
        residual_input = self.IntLayerNorm(layer + output_embedding)
        residual_layer = self.ResidualLayer.forward(residual_input, transformed_input, transformed_input)
        feed_forward_input = self.ResLayerNorm(residual_layer + residual_input)
        feed_forward = self.FeedForward.forward(feed_forward_input)
        return self.OutLayerNorm(feed_forward_input + feed_forward)


def PEsin(x, d_model=512): #2i
     # read in?
    i = torch.where(x != torch.nan)[0]
    return torch.sin(x/torch.pow(10000.0, 2*i/d_model))


def PEcos(x, d_model=512): # 2i+1
    i = torch.where(x != torch.nan)[0]
    return torch.cos(x/torch.pow(10000.0, 2*i/d_model))
