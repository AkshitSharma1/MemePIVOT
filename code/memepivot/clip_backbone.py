import torch
import torch.nn.functional as F


class FrozenCLIPBackbone:
    def __init__(self, model_name: str, image_size: int = 336, device: str = 'cuda'):
        try:
            from transformers import CLIPModel, CLIPProcessor, CLIPTokenizerFast
        except ImportError as exc:
            raise ImportError(
                'CLIP backend requires transformers. Install it with: pip install transformers'
            ) from exc

        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() or device == 'cpu' else 'cpu')
        self.image_size = int(image_size)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval().requires_grad_(False)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name)
        self.text_max_len = int(self.model.config.text_config.max_position_embeddings)
        self.embed_dim = int(self.model.config.projection_dim)
        self.patch_size = int(self.model.config.vision_config.patch_size)

    def encode_image_batch(self, images):
        inputs = self.processor(images=images, return_tensors='pt')
        pixel_values = inputs['pixel_values'].to(self.device)
        outputs = self.model.vision_model(pixel_values=pixel_values)
        hidden = outputs.last_hidden_state
        global_token = self.model.visual_projection(hidden[:, :1, :])
        patch_tokens = self.model.visual_projection(hidden[:, 1:, :])
        global_token = F.normalize(global_token, p=2, dim=-1).detach().cpu()
        patch_tokens = F.normalize(patch_tokens, p=2, dim=-1).detach().cpu()
        return {
            'image_cls': global_token.squeeze(1),
            'image_global_tokens': global_token,
            'patch_tokens': patch_tokens,
        }

    def encode_text_ids(self, token_ids: torch.Tensor, paddings: torch.Tensor):
        token_ids = token_ids.to(self.device)
        attention_mask = (~paddings.bool()).long().to(self.device)
        outputs = self.model.text_model(
            input_ids=token_ids,
            attention_mask=attention_mask,
        )
        pooled = self.model.text_projection(outputs.pooler_output)
        hidden = self.model.text_projection(outputs.last_hidden_state)
        pooled = F.normalize(pooled, p=2, dim=-1)
        hidden = F.normalize(hidden, p=2, dim=-1)
        return pooled.detach().cpu(), hidden.detach().cpu()
