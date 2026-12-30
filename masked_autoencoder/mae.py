import torch
import torch.nn as nn

def patchify(imgs: torch.Tensor, patch_size=4) -> torch.Tensor:
    """
    Convert images (B,C,H,W) in patches (B,N,P*P*C)
    SVHN (P=4): (B, 3, 32, 32) -> (B, 64, 48).

    Args:
        imgs (torch.tensor): Images to convert
        patch_size (int, optional): Patch size. Defaults to 4.

    Returns:
        torch.tensor: Patched images
    """

    B,C,H,W = imgs.shape
    P = patch_size

    # rows of patches
    h = H//P
    # columns of patches
    w = W//P

    # H -> (h, P) and W -> (w, P)
    x = imgs.reshape(B,C,h,P,w,P)
    # Shape: (B,3,8,4,8,4)

    # Bring patches index in front and values last
    y = x.permute(0,2,4,3,5,1)
    # Shape: (B,8,8,4,4,3)

    # Create tokens by fattening the patches and rgb
    x_patches = y.reshape(B,h*w,P*P*C)
    # Shape: (B,64,48)

    # Every image is converted to 64 tokens and every token has 48 values
    return x_patches


def unpatchify(x_patches: torch.Tensor, patch_size:int = 4, channels:int = 3) -> torch.Tensor:
    """
    Convert patches (B,N,P*P*C) to images (B,C,H,W)
    SVHN (P=4): (B,64,48) -> (B,3,32,32)

    Args:
        x_patches (torch.tensor): patches of the images
        patch_size (int, optional): patch size used in pathcify. Defaults to 4.
        channels (int, optional): CHannels of the image (e.g rgb=3). Defaults to 3.

    Returns:
        torch.Tensor: Images
    """

    B,N,D_patch = x_patches.shape
    P = patch_size
    C = channels

    # Assume square images (e.g 8*8 = 64)
    h = w = int(N**0.5)

    x = x_patches.reshape(B,h,w,P,P,C)
    # Shape: (B,8,8,4,4,3)

    x = x.permute(0,5,1,3,2,4)
    # Shape (B,3,8,4,8,4)

    x=x.reshape(B,C,h*P,w*P)
    # Shape (B,3,32,32)

    return x



class PatchEmbeddings(nn.Module):
    """
    Converts Images (B,C,H,W) in patch embeddings (B,N,embedding_dimension)
    using patchify() and a linear projection
    """

    def __init__(self, img_size: int =32, patch_size: int = 4, in_channels:int = 3, embed_dim:int = 128):
        super().__init__()
        self.image_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        patch_dim = patch_size*patch_size*in_channels

        # Define the linear projection which converts patch_dim -> embed_dim
        self.proj = nn.Linear(patch_dim, embed_dim)

    def forward(self, images:torch.Tensor) -> torch.Tensor:

        x = patchify(images,self.patch_size)
        # Shape: (B,64,48)
        x = self.proj(x)
        # Shape: (B,64,128)

        return x


def get_2d_sincos_pos_embed(grid_size: int, embed_dim: int)-> torch.Tensor:
    """
    Create a 2D sunisoidal Positional embedding with shape: (1,N,embed_dim)
    where N = grid_size*grid_size

    Args:
        grid_size (int): size of the grid
        embed_dim (int): the dimension of the positional embedding

    Returns:
        torch.Tensor: positional embedding
    """

    # Half dimensions for row(h) and half for column(w)
    d_half = embed_dim//2

    # Create the 2D grid (r,c) and flatten (N,)
    grid = torch.arange(grid_size,dtype=torch.float32)
    grid_h, grid_w = torch.meshgrid(grid,grid,indexing="ij")

    grid_h = torch.flatten(grid_h)
    grid_w = torch.flatten(grid_w)

    # Calculate the frequencies omega = 1 / 10000^(2k / d_half) for k = 0,..., d_half//2 - 1
    k = torch.arange(d_half // 2, dtype=torch.float32) # (32,)
    omega = 1 / 10000 ** (2 * k / d_half)

    # Angles = position * frequencies (using broadcasting (N,1) * (1,32) -> (N,32))
    angles_h = grid_h.unsqueeze(1) * omega.unsqueeze(0)
    angles_w = grid_w.unsqueeze(1) * omega.unsqueeze(0)
    # angles Shape: (N,32)

    # Apply sin and cos and concat -> (N,32) - (N,32) -> (N,64)
    emb_h = torch.cat([torch.sin(angles_h), torch.cos(angles_h)], dim=1) 
    emb_w = torch.cat([torch.sin(angles_w), torch.cos(angles_w)], dim=1) 

    # Concatenate emb_h and emb_w -> (N,128) and add abtch dimension -> (1,N,128)
    pos_embedding = torch.cat([emb_h,emb_w], dim=1).unsqueeze(0)

    return pos_embedding




class MultiHeadSelfAttention(nn.Module):
    """
    Implements the Multi Head Self Attention
    Input: (B,N,embed_dim)
    Output: (B,N,embed_dim)
    """

    def __init__(self,embed_dim:int = 128, num_heads:int = 4):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = self.embed_dim // self.num_heads # dk=128//4=32
        self.scale = self.head_dim ** -0.5 # 1/sqrt(d_k)

        self.q_proj = nn.Linear(self.embed_dim,self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim,self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim,self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim,self.embed_dim)


    def forward(self, x: torch.Tensor) -> torch.Tensor:

        B, N, D = x.shape

        # Calculate Q,K,V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # Shape: (B,N,D)

        # Split the dimension D in (num_heads, head_dim)
        q = q.reshape(B,N,self.num_heads,self.head_dim).transpose(1,2)
        k = k.reshape(B,N,self.num_heads,self.head_dim).transpose(1,2)
        v = v.reshape(B,N,self.num_heads,self.head_dim).transpose(1,2)
        # Shape: (B, num_heads, N, heads_dim)

        # Calculate the scaled dot product Scores
        scores = (q @ k.transpose(-2,-1)) * self.scale
        # Shape: (B,num_heads,N,N)

        # Row wise softmax
        attention = torch.softmax(scores,dim=-1)
        # Shape: (B, num_heads,N,N)

        # Weighted Sum of Values
        out = attention @ v
        # Shape: (B, num_heads, N, heads_dim)

        # Concatenate the output of every head
        out = out.transpose(1,2).reshape(B,N,D)
        # Shape: (B,N,D)

        # Final linear projection of the concatenated output
        out = self.out_proj(out)

        return out


class TransformerBlock(nn.Module):
    """
    Pre-LN Transformer Block
    Input: (B,N,embed_dim)
    Output: (B,N,embed_dim)
    """

    def __init__(self, embed_dim:int = 128, num_heads:int = 4, mlp_ratio:int = 4):
        super().__init__()

        # MLP Hidden layer to stretch the input to mlp_ratio* dimension
        mlp_hidden_dim =int(embed_dim*mlp_ratio)

        # First LayerNorm and Attention
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim=embed_dim,num_heads=num_heads)

        # Second LayerNorm and 2 layer GELU MLP
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim,mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, embed_dim)
        ) 

    def forward(self, x:torch.Tensor) -> torch.Tensor:

        # Sub-Layer 1: (Pre-LN + MHSA + Residual)
        x_norm = self.norm1(x)
        x_d = self.attn(x_norm)
        x = x + x_d
        # Shape: (B,N,embed_dim)

        # Sub-Layer 2: (Pre-LN + MLP + Residual)
        x_norm = self.norm2(x)
        x_d = self.mlp(x_norm)
        x = x + x_d
        # Shape: (B,N,embed_dim)

        return x

def random_masking(x: torch.Tensor, mask_ratio:float = 0.75) -> tuple:
    """
    Create random masking for each image of the batch

    Args:
        x (torch.Tensor): tokens with positional embeddings (B,N,D)
        mask_ratio (float, optional): Ratio of the pixels to mask. Defaults to 0.75.

    Returns:
        x_vis:(B, L_keep, D) — only visible tokens
        mask:(B, N)         — 0 = visible, 1 = hidden (In original indexing 0..N-1)
        ids_restore:(B, N)         — inverse indexing for unshuffling in Decoder
    """

    B, N, D = x.shape
    len_keep = int(N*(1.0-mask_ratio))  # e.g 64*0.25=16

    # Create random noise in [0,1]
    noise = torch.rand(B,N,device=x.device)
    # Shape: (B,N)

    # Create the ids shuffling by sorting the indexes of the noise and ids restore by sorting the indexes of ids_shuffle
    ids_shuffle = torch.argsort(noise,dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    # Shape: (B,N)

    # keep the first len_keep tokens
    ids_keep = ids_shuffle[:, :len_keep]
    # Shape: (B, len_keep)

    # Keep the visible tokens
    idx = ids_keep.unsqueeze(-1).repeat(1,1,D)
    x_vis = torch.gather(x, dim=1, index=idx)
    # Shape: (B,len_keep,D)

    # Create the mask
    mask_shuffled = torch.ones((B,N), device=x.device)
    mask_shuffled[:, :len_keep] = 0

    # Invert the Shuffling of the mask
    mask = torch.gather(mask_shuffled,dim=1,index=ids_restore)

    return x_vis, mask, ids_restore



class MaskedAutoencoderViT(nn.Module):
    """
    Asymmetric Masked Vision Transformer Autoencoder
    Default configs for SVHN (32x32, patch_size=4 -> N=64 Tokens)
    """

    def __init__(self, img_size=32, patch_size=4,in_channels=3, enc_dim=128, enc_depth=4, enc_heads=4, dec_dim=64, dec_depth=2, dec_heads=4, mlp_ratio=4):
        super().__init__()

        self.patch_size = patch_size
        self.in_channels = in_channels
        self.patch_dim = patch_size*patch_size*in_channels

        # --- ENCODER ---
        self.patch_embed = PatchEmbeddings(img_size=img_size,patch_size=patch_size,in_channels=in_channels,embed_dim=enc_dim)
        grid_size = self.patch_embed.grid_size

        # 2D Sunisoidal positional embedding for the encoder (1,64,enc_dim)
        self.register_buffer("pos_embed_enc", get_2d_sincos_pos_embed(grid_size=grid_size, embed_dim=enc_dim))

        # Modulelist with every Transformer block of the encoder
        self.enc_blocks = nn.ModuleList([TransformerBlock(embed_dim=enc_dim,num_heads=enc_heads,mlp_ratio=mlp_ratio) for _ in range(enc_depth)])
        self.enc_norm = nn.LayerNorm(enc_dim)

        # BRIDGE AND DECODER

        # Linear projection from enc_dim to dec_dim
        self.decoder_embed = nn.Linear(enc_dim,dec_dim)

        # Trainable MASK token with shape (1,1,dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1,1,dec_dim))
        nn.init.normal_(self.mask_token,std=0.02)

        # 2D Sunisoidal positional embedding for the decoder (1,64,dec_dim)
        self.register_buffer("pos_embed_dec", get_2d_sincos_pos_embed(grid_size=grid_size, embed_dim=dec_dim))

        # Modulelist with Transformer blocks for the decoder
        self.dec_blocks = nn.ModuleList([TransformerBlock(embed_dim=dec_dim,num_heads=dec_heads,mlp_ratio=mlp_ratio) for _ in range(dec_depth)])
        # Normalization
        self.dec_norm = nn.LayerNorm(dec_dim)
        # Final Prediction 
        self.decoder_pred = nn.Linear(dec_dim,self.patch_dim)

    def forward_encoder(self,images:torch.Tensor,mask_ratio:float = 0.75):

        # Linear Projection for patch dimensions
        patch_embeddings = self.patch_embed(images=images)  # (B,64,enc_dim)
        # Add positional embedding
        patch_embeddings = patch_embeddings + self.pos_embed_enc    # (B,64,enc_dim)
        # Get Visible tokens 
        x_vis, mask, ids_restore = random_masking(patch_embeddings, mask_ratio=mask_ratio) # x_vis (B, 16, enc_dim), mask (B, 64), ids_restore (B, 64)
        # Pass the visible tokens through every block of the encoder
        for encoder_block in self.enc_blocks: 
            x_vis = encoder_block(x_vis)
        x_vis = self.enc_norm(x_vis)

        return x_vis, mask, ids_restore


    def forward_decoder(self, latent:torch.Tensor, ids_restore:torch.Tensor):

        # Project latent in dec_dim dimension
        x = self.decoder_embed(latent)  # (B,l_keep,dec_dim)
        B, L_keep, D_dec = x.shape
        N = ids_restore.shape[1]
        num_masked = N - L_keep

        # Create mask tokens and add them in x
        mask_tokens = self.mask_token.repeat(B, num_masked, 1) # (B, num_masked, dec_dim)
        x_shuffled = torch.cat([x,mask_tokens], dim=1)         # (B, N, dec_dim)

        # Inverse the shuffling using ids_restore
        idx = ids_restore.unsqueeze(-1).repeat(1,1,D_dec)  
        x = torch.gather(x_shuffled, dim=1, index=idx)

        # Add positional embeddings
        x = x + self.pos_embed_dec # (B,N,dec_dim)

        # Pass the tokens through every block of the decoder
        for decoder_block in self.dec_blocks:
            x = decoder_block(x)
        # Normalize
        x = self.dec_norm(x)
        # Final Predictions
        pred = self.decoder_pred(x)

        return pred


    def forward_loss(self, images, pred, mask):
        # Masked MSE

        target_patches = patchify(images,self.patch_size) # (B,N,48)
        mse = ((pred-target_patches)**2).mean(dim=-1) # (B,N)
        loss = (mse * mask).sum() / mask.sum()

        return loss

    def forward(self, images, mask_ratio = 0.75):

        x_vis, mask, ids_restore = self.forward_encoder(images,mask_ratio)
        pred = self.forward_decoder(x_vis,ids_restore)
        loss = self.forward_loss(images,pred,mask)

        return loss, pred, mask

    @torch.no_grad()
    def reconstruct(self, imgs: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Keep the visible patches and add the predictions of the model in the masked positions
        """
        target = patchify(imgs, self.patch_size)                    # (B, N, 48)
        mask_expanded = mask.unsqueeze(-1)                          # (B, N, 1)
        combined = (1.0 - mask_expanded) * target + mask_expanded * pred
        recon_imgs = unpatchify(combined, self.patch_size, self.in_channels)
        return torch.clamp(recon_imgs, 0.0, 1.0)

        