import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union, Tuple, Iterable

class SiglipVisionConfig:
    def __init__(
      self,
      hidden_size = 768, # size of the embedding vector
      num_hidden_layers = 12,   #num of transformer encoder layers
      num_attention_heads = 12,  # number of attention heads
      intermediate_size = 3072,  # size of the intermediate layer in the transformer
      num_channels = 3,  # number of input channels (e.g., RGB)
      image_size = 224,  # size of the input image
      patch_size = 16,  # size of the patches to be extracted from the image
      attention_dropout = 0.1,  # dropout rate for regularization
      layer_norm_eps = 1e-6,  # epsilon for layer normalizatio
      num_image_tokens :int = None,  # number of image tokens (patches) in the input
      **kwargs
    ):
        
        super().__init__()
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.layer_norm_eps = layer_norm_eps
        self.attention_dropout = attention_dropout
        self.num_image_tokens = num_image_tokens if num_image_tokens is not None else (image_size // patch_size) ** 2


class SiglipVisionEmbeddings(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.num_channels = config.num_channels
        self.hidden_size = config.hidden_size
        self.image_size = config.image_size
        self.embed_dim = config.hidden_size

        # Calculate the number of patches
        self.num_patches = (config.image_size // config.patch_size) ** 2

        # Create a convolutional layer to extract patches
        self.patch_embedding = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=self.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding="valid"  # No padding to ensure patches are of size patch_size
        )

        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(self.num_positions,self.embed_dim) # lookup table
        self.register_buffer( 
            "position_ids",
            torch.arange(self.num_positions).expand((1,-1)),
            persistent=False
        )

    def forward(self,pixel_values:torch.FloatTensor)->torch.Tensor:
        _, _, height, width = pixel_values.shape # [ Batch Size , Channels , Height , Width ]

        patch_embeds = self.patch_embedding(pixel_values) # [Batch_Size , Embed_Dim , Num_Patches_H, Num_Patches_W] - > [Batch_Size , Embed_Dum , Num_Patches]
        # Num_Patches = Num_Patches_H * Num_Patches_W
        
        embeddings = patch_embeds.flatten(2)

        embeddings = embeddings.transpose(1,2) # [Batch_Size , Num_Patches , Embed_Dim]

        embeddings = embeddings + self.position_embedding(self.position_ids)

        return embeddings
    
class SiglipMLP(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.config = config
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size) # Expanding the size from 768 to 3072
        self.fc2 = nn.Linear(config.intermediate_size,config.hidden_size)

    def forward(self,hidden_states:torch.Tensor)->torch.Tensor:
        hidden_states = self.fc1(hidden_states) # [ BatchSize , Num_Patches , Embed_Dim] -> [BatchSize , Num_Patches , IntermediateSize]
        hidden_states = nn.functional.gelu(hidden_states , approximate="tanh")
        hidden_states = self.fc2(hidden_states) # [ BatchSize , Num_Patches , IntermediateSize] -> [BatchSize , Num_Patches , Embed_Dim]
        return hidden_states
    

class SiglipAttention(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5 # Equivalent to 1 / sqrt(self.head_dim)
        self.dropout = config.attention_dropout


        self.k_proj = nn.Linear(self.embed_dim,self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim,self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim,self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim,self.embed_dim)

        

    def forward(self,hidden_states :torch.Tensor)-> Tuple[torch.Tensor, Optional[torch.Tensor]]:

        # hidden states : [Batch_Size , Num_Patches , Embed_Dim]
        batch_size , seq_len , _ = hidden_states.size()

        query_states = self.q_proj(hidden_states) #[Batch_Size , Num_Patches , Embed_Dim]
        key_states = self.k_proj(hidden_states)   #[Batch_Size , Num_Patches , Embed_Dim]
        value_states = self.v_proj(hidden_states) #[Batch_Size , Num_Patches , Embed_Dim]

        query_states = query_states.view(batch_size,seq_len,self.num_heads,self.head_dim).transpose(1,2) # [ BatchSize , Num_Heads , Num_Patches , Head_Dime]
        key_states = key_states.view(batch_size,seq_len,self.num_heads,self.head_dim).transpose(1,2) # [ BatchSize , Num_Heads , Num_Patches , Head_Dime]
        value_states = value_states.view(batch_size,seq_len,self.num_heads,self.head_dim).transpose(1,2) # [ BatchSize , Num_Heads , Num_Patches , Head_Dime]

        # Calculate the attention using the formula Q * K^T / sqrt(d_k). attn_weights : [Batch_Size , Num_Heads , Num_Patches , Num_Patches]

        attn_weights = (torch.matmul(query_states,key_states.transpose(2,3)) * self.scale)


        if attn_weights.size() != (batch_size, self.num_heads, seq_len, seq_len):
            raise ValueError(f"Attention weights shape mismatch: {attn_weights.size()} != {(batch_size, self.num_heads, seq_len, seq_len)}")
        
        attn_weights = nn.functional.softmax(attn_weights,dim=-1,dtype=torch.float32).to(query_states.dtype)

        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout , training=self.training)

        attn_output = torch.matmul(attn_weights,value_states)

        if attn_weights.size() != (batch_size, self.num_heads, seq_len, seq_len):
            raise ValueError(f"Attention weights shape mismatch: {attn_weights.size()} != {(batch_size, self.num_heads, seq_len, seq_len)}")
        
        attn_output = attn_output.transpose(1,2).contiguous() # [Batch_Size , Num_Patches, Num_Heads, Embed_Dim]
        attn_output = attn_output.reshape(batch_size, seq_len, self.embed_dim) # [Batch_Size , Num_Patches , Embed_Dim] # Concatenate the heads
        attn_output = self.out_proj(attn_output) # [Batch_Size , Num_Patches , Embed_Dim] # Multiply by the output projection matrix

        return attn_output, attn_weights  # Return the attention output and the attention weights for visualization or further processing


class SiglipEncoder(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.num_hidden_layers = config.num_hidden_layers
        self.layers = nn.ModuleList([SiglipLayerEncoder(config) for _ in range(self.num_hidden_layers)])

    def forward(self, input_embeddings: torch.Tensor) -> torch.Tensor:
        # input_embeddings : [Batch_Size , Num_Patches , Embed_Dim]
        hidden_states = input_embeddings
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(hidden_states)
        return hidden_states


# Encoder of the transformer
class SiglipLayerEncoder(nn.Module): 
    def __init__(self, config:SiglipVisionConfig):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.self_attn = SiglipAttention(config)
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)

    def forward(self,hidden_states :torch.Tensor )->torch.Tensor:
        #residual = [Batch_Size , Num_Patches , Embed_Dim]
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states) # Does not change the shape [Batch_Size , Num_Patches , Embed_Dim]
        hidden_states, _ = self.self_attn(hidden_states=hidden_states) # Does not change the shape [Batch_Size , Num_Patches , Embed_Dim]
        hidden_states = residual + hidden_states                    #[Batch_Size , Num_Patches , Embed_Dim]
        residual = hidden_states                                    #[Batch_Size , Num_Patches , Embed_Dim]
        hidden_states = self.layer_norm2(hidden_states)             #[Batch_Size , Num_Patches , Embed_Dim]
        hidden_states = self.mlp(hidden_states)                     #[Batch_Size , Num_Patches , Embed_Dim]
        hidden_states = residual + hidden_states                    #[Batch_Size , Num_Patches , Embed_Dim]
        return hidden_states
        
class SiglipVisionTransformer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size
        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

    def forward(self, pixel_values : torch.Tensor) -> torch.Tensor:
       #pixel values : [Batch_Size , Channels , Height , Width] -> [Batch_Size, Num_Patches, Embedding_Size]
       hidden_states = self.embeddings(pixel_values)
       last_hidden_state = self.encoder(input_embeddings=hidden_states)
       last_hidden_state = self.post_layernorm(last_hidden_state)
       return last_hidden_state

class SiglipVisionModel(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.vision_model = SiglipVisionTransformer(config)

    def forward(self, pixel_values)-> tuple:
        # [Batch, Channels, Height, Width] -> [Batch, Num_Patches, Embedding_Size]
        return self.vision_model(pixel_values=pixel_values)
    


    # SiglipVisionModel
        #----> SiglipVisionTransformer
            #---->SigLipVisionEmbeddings
            #---->SiglipEncoder
                #---->SiglipLayerEncoder
                    #---->SiglipAttention
                    #---->SiglipMLP


    #PaliGemma
    #------> SigLipVisionModel
    #------> PaliGemmaMultiModalProjector
    #------> GemmaForCausalLM (Decoder Language Model)
            #------> Gemma
                #----> GemmaDecoderLayer
            #------> GemmaRMSNorm
            
    