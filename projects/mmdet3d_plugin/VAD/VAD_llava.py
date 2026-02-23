import json
import re
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from mmdet.models import DETECTORS
from mmdet.utils import get_root_logger

from projects.mmdet3d_plugin.VAD.VAD import VAD


class QFormerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout=0.0, context_size=None):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        if context_size is None or int(context_size) == int(hidden_size):
            self.cross_attn = nn.MultiheadAttention(
                hidden_size,
                num_heads,
                dropout=dropout,
                batch_first=True,
            )
        else:
            self.cross_attn = nn.MultiheadAttention(
                hidden_size,
                num_heads,
                dropout=dropout,
                batch_first=True,
                kdim=int(context_size),
                vdim=int(context_size),
            )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)

    def forward(self, query_tokens, context_tokens, context_padding_mask=None):
        q = self.norm1(query_tokens)
        q_attn, _ = self.self_attn(q, q, q, need_weights=False)
        query_tokens = query_tokens + q_attn

        q = self.norm2(query_tokens)
        q_cross, _ = self.cross_attn(
            q,
            context_tokens,
            context_tokens,
            key_padding_mask=context_padding_mask,
            need_weights=False,
        )
        query_tokens = query_tokens + q_cross

        q = self.norm3(query_tokens)
        query_tokens = query_tokens + self.ffn(q)
        return query_tokens


class PlanningTokenAdapter(nn.Module):
    def __init__(
        self,
        hidden_size,
        context_size=None,
        num_query_tokens=8,
        num_layers=2,
        num_heads=8,
        dropout=0.0,
        internal_dim=768,
    ):
        super().__init__()
        if int(internal_dim) % int(num_heads) != 0:
            raise ValueError(f"internal_dim ({internal_dim}) must be divisible by num_heads ({num_heads}).")

        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, internal_dim) * 0.02)
        if context_size is not None and int(context_size) != int(internal_dim):
            self.context_proj = nn.Linear(int(context_size), int(internal_dim))
        else:
            self.context_proj = nn.Identity()
        self.blocks = nn.ModuleList(
            [
                QFormerBlock(
                    internal_dim,
                    num_heads,
                    dropout=dropout,
                    context_size=internal_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(internal_dim)
        self.output_proj = nn.Sequential(
            nn.Linear(internal_dim, hidden_size),
            nn.LayerNorm(hidden_size),
        )

    def forward(self, context_tokens, context_padding_mask=None):
        batch_size = context_tokens.shape[0]
        context_tokens = self.context_proj(context_tokens)
        query_tokens = self.query_tokens.expand(batch_size, -1, -1)
        for block in self.blocks:
            query_tokens = block(query_tokens, context_tokens, context_padding_mask)
        return self.output_proj(self.out_norm(query_tokens))


@DETECTORS.register_module()
class VADLLaVA(VAD):
    """VAD wrapper with planning-token adapters + LoRA on LLaVA LM."""

    def __init__(
        self,
        *args,
        llava_enabled=False,
        llava_model_name="llava-hf/llava-1.5-7b-hf",
        llava_device="cuda",
        llava_dtype="float16",
        llava_max_new_tokens=128,
        llava_replace_ego_fut_preds=False,
        llava_freeze=True,
        llava_text_template=None,
        llava_bev_topk=128,
        llava_max_agents=20,
        llava_max_map_vectors=20,
        llava_use_planning_adapter=True,
        llava_use_projector=True,
        llava_adapter_query_tokens=8,
        llava_adapter_num_layers=2,
        llava_adapter_num_heads=8,
        llava_adapter_dropout=0.0,
        llava_adapter_internal_dim=768,
        llava_use_lora=True,
        llava_lora_r=8,
        llava_lora_alpha=16,
        llava_lora_dropout=0.05,
        llava_lora_target_modules=None,
        llava_lora_modules_to_save=None,
        llava_hidden_size_hint=4096,
        llava_retry_init=False,
        llava_strict_freeze=False,
        llava_no_grad_forward=False,
        llava_train_prompt="Predict future ego delta waypoints in ego frame.",
        llava_plan_loss_weight=1.0,
        llava_use_plan_constraint_loss=True,
        llava_ego_lcf_dim=9,
        llava_checkpoint_mode="full",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.llava_enabled = llava_enabled
        self.llava_model_name = llava_model_name
        self.llava_device = llava_device
        self.llava_dtype = llava_dtype
        self.llava_max_new_tokens = llava_max_new_tokens
        self.llava_replace_ego_fut_preds = llava_replace_ego_fut_preds
        self.llava_freeze = llava_freeze
        self.llava_bev_topk = llava_bev_topk
        self.llava_max_agents = llava_max_agents
        self.llava_max_map_vectors = llava_max_map_vectors

        self.llava_use_planning_adapter = llava_use_planning_adapter
        self.llava_use_projector = llava_use_projector
        self.llava_adapter_query_tokens = llava_adapter_query_tokens
        self.llava_adapter_num_layers = llava_adapter_num_layers
        self.llava_adapter_num_heads = llava_adapter_num_heads
        self.llava_adapter_dropout = llava_adapter_dropout
        self.llava_adapter_internal_dim = llava_adapter_internal_dim

        self.llava_use_lora = llava_use_lora
        self.llava_lora_r = llava_lora_r
        self.llava_lora_alpha = llava_lora_alpha
        self.llava_lora_dropout = llava_lora_dropout
        self.llava_lora_target_modules = llava_lora_target_modules
        self.llava_lora_modules_to_save = llava_lora_modules_to_save
        self.llava_hidden_size_hint = llava_hidden_size_hint
        self.llava_retry_init = llava_retry_init
        self.llava_strict_freeze = llava_strict_freeze
        self.llava_no_grad_forward = llava_no_grad_forward or llava_strict_freeze
        self.llava_train_prompt = llava_train_prompt
        self.llava_plan_loss_weight = llava_plan_loss_weight
        self.llava_use_plan_constraint_loss = llava_use_plan_constraint_loss
        self.llava_ego_lcf_dim = llava_ego_lcf_dim
        self.llava_checkpoint_mode = llava_checkpoint_mode

        self.llava_text_template = llava_text_template or (
            "You are an autonomous driving planner.\n"
            "Use the planning tokens and scene summary to predict future ego waypoints.\n"
            f"Predict exactly {self.fut_ts} delta waypoints in ego frame.\n"
            'Output STRICT JSON only: {"waypoints": [[dx1,dy1], ..., [dxN,dyN]]}.'
        )

        self._llava_model = None
        self._llava_processor = None
        self._llava_tokenizer = None
        self._llava_hidden_size = llava_hidden_size_hint
        self._llava_runtime_error = None
        self._llava_peft_error = None
        self._llava_lora_applied = False
        self._llava_train_modules_initialized = False
        self._llava_init_state = "not_started"
        self._logger = get_root_logger()
        self._log_once_keys = set()

        self._token_projectors = nn.ModuleDict()
        self._planning_adapters = nn.ModuleDict()
        self._planning_type_bias = nn.ParameterDict()
        self._train_projectors = nn.ModuleDict()
        self._llava_plan_head = None

        if (not self.llava_use_projector) and (not self.llava_use_planning_adapter):
            raise ValueError("When llava_use_projector=False, llava_use_planning_adapter must be True.")
        if self.llava_checkpoint_mode not in {"full", "no_llava_base", "adapter_only"}:
            raise ValueError(
                "llava_checkpoint_mode must be one of {'full', 'no_llava_base', 'adapter_only'}."
            )

        # Important: do not load LLaVA in __init__.
        # Keep DDP init memory low; load LLaVA lazily in first forward.
        self._lazy_init_planning_adapters(self._llava_hidden_size)
        self._lazy_init_train_modules()

    @staticmethod
    def _strip_state_prefix(key, prefix):
        if prefix and key.startswith(prefix):
            return key[len(prefix):]
        return key

    def _is_llava_adapter_state_key(self, local_key):
        return (
            local_key.startswith("_planning_adapters.")
            or local_key.startswith("_planning_type_bias.")
            or local_key.startswith("_llava_plan_head.")
            or local_key.startswith("_train_projectors.")
            or local_key.startswith("_token_projectors.")
        )

    def _is_llava_lora_state_key(self, local_key):
        if not local_key.startswith("_llava_model."):
            return False
        if "lora_" in local_key:
            return True
        if self.llava_lora_modules_to_save is not None:
            for module_name in self.llava_lora_modules_to_save:
                if f".{module_name}." in local_key:
                    return True
        return False

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        state = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        if self.llava_checkpoint_mode == "full":
            return state

        filtered = OrderedDict()
        for key, value in state.items():
            local_key = self._strip_state_prefix(key, prefix)

            if self.llava_checkpoint_mode == "no_llava_base":
                if local_key.startswith("_llava_model.") and (not self._is_llava_lora_state_key(local_key)):
                    continue
                filtered[key] = value
                continue

            # adapter_only
            if self._is_llava_adapter_state_key(local_key) or self._is_llava_lora_state_key(local_key):
                filtered[key] = value

        return filtered

    @staticmethod
    def _set_module_requires_grad(module, requires_grad):
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad = requires_grad

    def _is_rank0(self):
        return (not torch.distributed.is_available()
                or not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0)

    def _log_info_once(self, key, msg):
        if key in self._log_once_keys:
            return
        if self._is_rank0():
            self._logger.info(msg)
        self._log_once_keys.add(key)

    def _log_warning_once(self, key, msg):
        if key in self._log_once_keys:
            return
        if self._is_rank0():
            self._logger.warning(msg)
        self._log_once_keys.add(key)

    def train(self, mode=True):
        super().train(mode)
        # Runner will call model.train() every epoch; keep frozen LLaVA in eval mode.
        if self.llava_freeze and self._llava_model is not None:
            self._llava_model.eval()
        return self

    def _to_dtype(self, name: str):
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        return dtype_map.get(name.lower(), torch.float16)

    def _get_model_device_dtype(self) -> Tuple[torch.device, torch.dtype]:
        model_device = None
        if self._llava_model is not None and hasattr(self._llava_model, "device"):
            model_device = self._llava_model.device
        if model_device is None or str(model_device) == "meta":
            model_device = next(self._llava_model.parameters()).device
        model_dtype = next(self._llava_model.parameters()).dtype
        return model_device, model_dtype

    def _apply_lora_to_output(self):
        if not self.llava_use_lora:
            return True
        if self.llava_strict_freeze:
            # In strict freeze mode we skip LoRA so LLaVA has zero trainable params.
            return True
        if self._llava_lora_applied:
            return True

        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except Exception as exc:
            self._llava_peft_error = f"Failed to import peft: {exc}"
            return False

        target_modules = self.llava_lora_target_modules
        if target_modules is None:
            target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "up_proj",
                "down_proj",
                "gate_proj",
            ]

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.llava_lora_r,
            lora_alpha=self.llava_lora_alpha,
            lora_dropout=self.llava_lora_dropout,
            target_modules=list(target_modules),
            modules_to_save=self.llava_lora_modules_to_save,
            bias="none",
        )
        self._llava_model.language_model = get_peft_model(
            self._llava_model.language_model,
            lora_config,
        )
        self._llava_lora_applied = True
        return True

    def _freeze_llava_base(self):
        if self._llava_model is None or not self.llava_freeze:
            return

        self._llava_model.eval()
        for _, param in self._llava_model.named_parameters():
            param.requires_grad = False

        if self.llava_strict_freeze:
            return

        if self.llava_use_lora and self._llava_lora_applied:
            for name, param in self._llava_model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
            if self.llava_lora_modules_to_save is not None:
                for name, param in self._llava_model.named_parameters():
                    for module_name in self.llava_lora_modules_to_save:
                        if module_name in name:
                            param.requires_grad = True

    def _planning_context_dims(self):
        head = self.pts_bbox_head
        ego_mode = int(getattr(head, "ego_fut_mode", 3))
        fut_ts = int(getattr(head, "fut_ts", self.fut_ts))
        map_pts = int(getattr(head, "map_num_pts_per_vec", 20))
        code_size = int(getattr(head, "code_size", 10))
        return {
            "bev": int(getattr(head, "embed_dims", 256)),
            "agent": code_size + 1,
            "map": map_pts * 2 + 1,
            "ego": ego_mode * fut_ts * 2 + ego_mode + self.llava_ego_lcf_dim,
        }

    @staticmethod
    def _match_last_dim(tokens, target_dim):
        if tokens is None:
            return None
        cur_dim = int(tokens.shape[-1])
        target_dim = int(target_dim)
        if cur_dim == target_dim:
            return tokens
        if cur_dim > target_dim:
            return tokens[..., :target_dim]
        pad_shape = list(tokens.shape[:-1]) + [target_dim - cur_dim]
        pad = torch.zeros(pad_shape, device=tokens.device, dtype=tokens.dtype)
        return torch.cat([tokens, pad], dim=-1)

    def _lazy_init_planning_adapters(self, hidden_size):
        if not self.llava_use_planning_adapter:
            return
        if len(self._planning_adapters) > 0:
            return

        adapter_dtype = self._to_dtype(self.llava_dtype)
        planning_dims = self._planning_context_dims()
        for token_type in ["bev", "agent", "map", "ego"]:
            context_size = hidden_size if self.llava_use_projector else planning_dims[token_type]
            adapter = PlanningTokenAdapter(
                hidden_size=hidden_size,
                context_size=context_size,
                num_query_tokens=self.llava_adapter_query_tokens,
                num_layers=self.llava_adapter_num_layers,
                num_heads=self.llava_adapter_num_heads,
                dropout=self.llava_adapter_dropout,
                internal_dim=self.llava_adapter_internal_dim,
            )
            self._planning_adapters[token_type] = adapter.to(dtype=adapter_dtype)
            bias = nn.Parameter(torch.zeros(1, 1, hidden_size, dtype=adapter_dtype))
            nn.init.normal_(bias, std=0.02)
            self._planning_type_bias[token_type] = bias

        # If LLaVA forward is no_grad, adapter gradients can never propagate through LLM.
        if self.llava_no_grad_forward:
            self._set_module_requires_grad(self._planning_adapters, False)
            for _, bias in self._planning_type_bias.items():
                bias.requires_grad = False

    def _lazy_init_llava(self):
        if not self.llava_enabled:
            return False
        if self._llava_init_state == "ok":
            return True
        if self._llava_init_state == "failed" and not self.llava_retry_init:
            self._log_warning_once(
                "llava_init_skip_retry",
                f"[VADLLaVA] Skip retry after init failed. last_error={self._llava_runtime_error}",
            )
            return False
        if self._llava_model is not None and self._llava_processor is not None:
            self._llava_init_state = "ok"
            return True
        self._llava_init_state = "in_progress"
        try:
            from transformers import AutoProcessor, LlavaForConditionalGeneration
        except Exception as exc:
            self._llava_runtime_error = f"Failed to import transformers LLaVA: {exc}"
            self._llava_init_state = "failed"
            self._log_warning_once("llava_import_failed", f"[VADLLaVA] {self._llava_runtime_error}")
            return False

        try:
            dtype = self._to_dtype(self.llava_dtype)
            load_kwargs = {"torch_dtype": dtype}
            if self.llava_device in {"auto", "balanced", "balanced_low_0", "sequential"}:
                load_kwargs["device_map"] = self.llava_device
            self._llava_model = LlavaForConditionalGeneration.from_pretrained(
                self.llava_model_name,
                **load_kwargs,
            )
            if "device_map" not in load_kwargs:
                self._llava_model.to(self.llava_device)
            self._llava_processor = AutoProcessor.from_pretrained(self.llava_model_name)
            self._llava_tokenizer = self._llava_processor.tokenizer

            loaded_hidden = self._llava_model.language_model.config.hidden_size
            if self._llava_hidden_size is None:
                self._llava_hidden_size = loaded_hidden
            elif int(self._llava_hidden_size) != int(loaded_hidden):
                self._llava_runtime_error = (
                    f"Hidden size mismatch: hint={self._llava_hidden_size}, loaded={loaded_hidden}. "
                    "Please set llava_hidden_size_hint to the model hidden size."
                )
                self._llava_init_state = "failed"
                return False
            self._lazy_init_planning_adapters(self._llava_hidden_size)
            self._lazy_init_train_modules()
            lora_ok = self._apply_lora_to_output()
            if not lora_ok:
                self._llava_runtime_error = self._llava_peft_error
                self._llava_init_state = "failed"
                self._log_warning_once("llava_lora_failed", f"[VADLLaVA] {self._llava_runtime_error}")
                return False
            self._freeze_llava_base()
            self._llava_runtime_error = None
            self._llava_init_state = "ok"
            self._log_info_once(
                "llava_init_ok",
                f"[VADLLaVA] LLaVA init done on {self.llava_device} (hidden={self._llava_hidden_size}).",
            )
            return True
        except Exception as exc:
            self._llava_runtime_error = f"Failed to load LLaVA model '{self.llava_model_name}': {exc}"
            self._llava_model = None
            self._llava_processor = None
            self._llava_tokenizer = None
            self._llava_init_state = "failed"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._log_warning_once("llava_load_failed", f"[VADLLaVA] {self._llava_runtime_error}")
            return False

    def _lazy_init_train_modules(self):
        if self._llava_train_modules_initialized:
            return
        if self._llava_hidden_size is None:
            return

        head = self.pts_bbox_head
        hidden_size = self._llava_hidden_size
        ego_mode = int(getattr(head, "ego_fut_mode", 3))
        fut_ts = int(getattr(head, "fut_ts", self.fut_ts))
        if self.llava_use_projector:
            planning_dims = self._planning_context_dims()
            self._train_projectors["bev"] = self._build_projector(planning_dims["bev"], hidden_size)
            self._train_projectors["agent"] = self._build_projector(planning_dims["agent"], hidden_size)
            self._train_projectors["map"] = self._build_projector(planning_dims["map"], hidden_size)
            self._train_projectors["ego"] = self._build_projector(planning_dims["ego"], hidden_size)
        self._llava_plan_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, ego_mode * fut_ts * 2),
        )

        # If LLaVA forward is no_grad, projector gradients cannot propagate through LLM.
        # Keep plan head trainable (it consumes detached hidden states).
        if self.llava_no_grad_forward:
            self._set_module_requires_grad(self._train_projectors, False)
            self._set_module_requires_grad(self._planning_adapters, False)
            for _, bias in self._planning_type_bias.items():
                bias.requires_grad = False

        self._llava_train_modules_initialized = True

    def _prepare_train_bev_tokens(self, outs, batch_size, device):
        bev = outs.get("bev_embed", None)
        if bev is None or not torch.is_tensor(bev):
            return None
        bev = bev.to(device=device).float()
        if bev.dim() == 3:
            if bev.shape[0] == batch_size:
                pass
            elif bev.shape[1] == batch_size:
                bev = bev.permute(1, 0, 2).contiguous()
            else:
                return None
        elif bev.dim() == 2:
            bev = bev.unsqueeze(0)
            if bev.shape[0] != batch_size:
                bev = bev.repeat(batch_size, 1, 1)
        else:
            return None

        if bev.shape[1] > self.llava_bev_topk:
            idx = torch.linspace(0, bev.shape[1] - 1, steps=self.llava_bev_topk, device=bev.device).long()
            bev = bev[:, idx, :]
        return bev

    def _prepare_train_agent_tokens(self, outs, device):
        agent_bbox = outs["all_bbox_preds"][-1].to(device=device).float()
        agent_cls = outs["all_cls_scores"][-1].to(device=device).float().sigmoid()
        agent_score = agent_cls.max(dim=-1)[0].unsqueeze(-1)
        tokens = torch.cat([agent_bbox, agent_score], dim=-1)
        if tokens.shape[1] > self.llava_max_agents:
            score = agent_score.squeeze(-1)
            topk = torch.topk(score, k=self.llava_max_agents, dim=1).indices
            batch_idx = torch.arange(tokens.shape[0], device=device).unsqueeze(-1).expand_as(topk)
            tokens = tokens[batch_idx, topk]
        return tokens

    def _prepare_train_map_tokens(self, outs, device):
        map_pts = outs["map_all_pts_preds"][-1].to(device=device).float()
        map_cls = outs["map_all_cls_scores"][-1].to(device=device).float().sigmoid()
        map_score = map_cls.max(dim=-1)[0].unsqueeze(-1)
        tokens = torch.cat([map_pts.flatten(start_dim=2), map_score], dim=-1)
        if tokens.shape[1] > self.llava_max_map_vectors:
            score = map_score.squeeze(-1)
            topk = torch.topk(score, k=self.llava_max_map_vectors, dim=1).indices
            batch_idx = torch.arange(tokens.shape[0], device=device).unsqueeze(-1).expand_as(topk)
            tokens = tokens[batch_idx, topk]
        return tokens

    def _prepare_train_ego_tokens(self, outs, ego_fut_cmd, ego_lcf_feat, device):
        ego_pred = outs["ego_fut_preds"].to(device=device).float()
        batch_size = ego_pred.shape[0]
        ego_pred_flat = ego_pred.flatten(start_dim=1)

        ego_mode = int(getattr(self.pts_bbox_head, "ego_fut_mode", ego_pred.shape[1]))
        cmd = ego_fut_cmd
        if cmd is None:
            cmd = torch.zeros((batch_size, ego_mode), device=device, dtype=torch.float32)
        else:
            cmd = cmd.to(device=device).float()
            while cmd.dim() > 2:
                cmd = cmd.squeeze(1)
            if cmd.shape[-1] != ego_mode:
                cmd = cmd[..., :ego_mode]
            if cmd.dim() == 1:
                cmd = cmd.unsqueeze(0)

        if ego_lcf_feat is None:
            lcf = torch.zeros((batch_size, self.llava_ego_lcf_dim), device=device, dtype=torch.float32)
        else:
            lcf = ego_lcf_feat.to(device=device).float()
            while lcf.dim() > 2:
                lcf = lcf.squeeze(1)
            if lcf.dim() == 1:
                lcf = lcf.unsqueeze(0)
            if lcf.shape[-1] < self.llava_ego_lcf_dim:
                pad = torch.zeros(
                    (lcf.shape[0], self.llava_ego_lcf_dim - lcf.shape[-1]),
                    device=device,
                    dtype=lcf.dtype,
                )
                lcf = torch.cat([lcf, pad], dim=-1)
            elif lcf.shape[-1] > self.llava_ego_lcf_dim:
                lcf = lcf[..., :self.llava_ego_lcf_dim]

        return torch.cat([ego_pred_flat, cmd, lcf], dim=-1).unsqueeze(1)

    def _encode_training_prefix(self, outs, ego_fut_cmd, ego_lcf_feat, device, dtype):
        if not self._llava_train_modules_initialized:
            return None

        batch_size = outs["ego_fut_preds"].shape[0]
        raw_tokens = {
            "bev": self._prepare_train_bev_tokens(outs, batch_size, device),
            "agent": self._prepare_train_agent_tokens(outs, device),
            "map": self._prepare_train_map_tokens(outs, device),
            "ego": self._prepare_train_ego_tokens(outs, ego_fut_cmd, ego_lcf_feat, device),
        }
        prefix_chunks = []
        planning_dims = self._planning_context_dims()
        for token_type in ["bev", "agent", "map", "ego"]:
            token = raw_tokens[token_type]
            if token is None:
                continue
            if self.llava_use_projector:
                proj = self._train_projectors[token_type].to(device=device)
                proj_token = proj(token).to(dtype=dtype)
            else:
                proj_token = self._match_last_dim(
                    token.to(device=device, dtype=dtype),
                    planning_dims[token_type],
                )
            if self.llava_use_planning_adapter:
                adapter = self._planning_adapters[token_type].to(device=device)
                proj_token = adapter(proj_token)
            if token_type in self._planning_type_bias:
                bias = self._planning_type_bias[token_type].to(device=device, dtype=dtype)
                proj_token = proj_token + bias
            prefix_chunks.append(proj_token)

        if len(prefix_chunks) == 0:
            return None
        return torch.cat(prefix_chunks, dim=1)

    def _forward_llava_plan_train(self, outs, ego_fut_cmd, ego_lcf_feat):
        if not self._lazy_init_llava():
            return None, self._llava_runtime_error
        if not self._llava_train_modules_initialized or self._llava_plan_head is None:
            return None, "llava train modules not initialized"

        tokenizer = self._llava_tokenizer
        model = self._llava_model
        lm_model = self._llava_model.language_model
        device, dtype = self._get_model_device_dtype()
        batch_size = outs["ego_fut_preds"].shape[0]

        prompts = [self.llava_train_prompt for _ in range(batch_size)]
        text_inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
        input_ids = text_inputs["input_ids"].to(device)
        attention_mask = text_inputs["attention_mask"].to(device)
        text_embeds = model.get_input_embeddings()(input_ids).to(dtype=dtype)

        prefix_embeds = self._encode_training_prefix(
            outs=outs,
            ego_fut_cmd=ego_fut_cmd,
            ego_lcf_feat=ego_lcf_feat,
            device=device,
            dtype=dtype,
        )

        if prefix_embeds is not None and prefix_embeds.shape[1] > 0:
            prefix_mask = torch.ones(
                (attention_mask.shape[0], prefix_embeds.shape[1]),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)
            inputs_embeds = torch.cat([prefix_embeds, text_embeds], dim=1)
        else:
            inputs_embeds = text_embeds

        pred = self._decode_llava_hidden_to_plan(
            lm_model=lm_model,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            batch_size=batch_size,
            device=device,
        )
        return pred, None

    def _decode_llava_hidden_to_plan(self, lm_model, inputs_embeds, attention_mask, batch_size, device):
        # Use the decoder backbone directly and read only last_hidden_state.
        # This avoids storing all layer hidden states, which significantly reduces memory.
        if hasattr(lm_model, "model") and hasattr(lm_model.model, "forward"):
            llm_backbone = lm_model.model
        elif hasattr(lm_model, "base_model") and hasattr(lm_model.base_model, "model"):
            base = lm_model.base_model.model
            if hasattr(base, "model") and hasattr(base.model, "forward"):
                llm_backbone = base.model
            else:
                llm_backbone = base
        else:
            raise RuntimeError("Cannot locate LLM backbone for last_hidden_state forward.")

        if self.llava_no_grad_forward:
            with torch.no_grad():
                lm_out = llm_backbone(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                    use_cache=False,
                    return_dict=True,
                )
        else:
            lm_out = llm_backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
        hidden = lm_out.last_hidden_state
        if self.llava_no_grad_forward:
            hidden = hidden.detach()
        pooled = hidden[:, -1, :]
        ego_mode = int(getattr(self.pts_bbox_head, "ego_fut_mode", 3))
        fut_ts = int(getattr(self.pts_bbox_head, "fut_ts", self.fut_ts))
        plan_head = self._llava_plan_head.to(device=device)
        pred = plan_head(pooled.float()).reshape(batch_size, ego_mode, fut_ts, 2)
        return pred

    def _pick_cmd_idx(self, ego_fut_cmd: Optional[torch.Tensor]) -> int:
        if ego_fut_cmd is None:
            return 0
        cmd = ego_fut_cmd
        if not torch.is_tensor(cmd):
            cmd = torch.as_tensor(cmd)
        cmd = cmd.detach().cpu()
        while cmd.dim() > 1:
            cmd = cmd[0]
        nonzero = torch.nonzero(cmd > 0)
        if nonzero.shape[0] == 0:
            return 0
        return int(nonzero[0, 0].item())

    def _safe_topk(self, scores, topk):
        if scores.numel() == 0:
            return torch.zeros((0,), dtype=torch.long, device=scores.device)
        topk = max(0, min(int(topk), scores.shape[0]))
        if topk == 0:
            return torch.zeros((0,), dtype=torch.long, device=scores.device)
        return torch.argsort(scores, descending=True)[:topk]

    def _normalize_bev_tokens(self, bev_embed, device):
        if bev_embed is None or not torch.is_tensor(bev_embed):
            return None
        bev = bev_embed.detach().to(device).float()
        if bev.dim() == 2:
            bev = bev.unsqueeze(0)
        elif bev.dim() == 3:
            if bev.shape[1] == 1:
                bev = bev.permute(1, 0, 2).contiguous()
            elif bev.shape[0] != 1:
                bev = bev[:1]
        else:
            return None
        if bev.shape[1] > self.llava_bev_topk:
            indices = torch.linspace(
                0,
                bev.shape[1] - 1,
                steps=self.llava_bev_topk,
                device=bev.device,
            ).long()
            bev = bev[:, indices, :]
        return bev

    def _build_agent_tokens(self, bbox_result, device):
        scores = bbox_result["scores_3d"].detach().to(device).float()
        labels = bbox_result["labels_3d"].detach().to(device).float()
        boxes = bbox_result["boxes_3d"].tensor.detach().to(device).float()
        if scores.numel() == 0:
            return None
        idx = self._safe_topk(scores, self.llava_max_agents)
        if idx.numel() == 0:
            return None
        token = torch.cat(
            [
                boxes[idx, :9],
                scores[idx, None],
                (labels[idx, None] / 10.0),
            ],
            dim=-1,
        )
        return token.unsqueeze(0)

    def _build_map_tokens(self, bbox_result, device):
        scores = bbox_result["map_scores_3d"].detach().to(device).float()
        points = bbox_result["map_pts_3d"].detach().to(device).float()
        if scores.numel() == 0:
            return None
        idx = self._safe_topk(scores, self.llava_max_map_vectors)
        if idx.numel() == 0:
            return None

        selected_pts = points[idx]
        token = torch.cat(
            [
                selected_pts.flatten(start_dim=1),
                scores[idx, None],
            ],
            dim=-1,
        )
        return token.unsqueeze(0)

    def _build_ego_tokens(self, bbox_result, cmd_idx, ego_fut_cmd, ego_lcf_feat, device):
        ego_fut_preds = bbox_result["ego_fut_preds"].detach().to(device).float()
        ego_mode = int(getattr(self.pts_bbox_head, "ego_fut_mode", ego_fut_preds.shape[0]))
        pred_flat = ego_fut_preds.reshape(-1)

        if ego_fut_cmd is None:
            cmd = torch.zeros((ego_mode,), device=device, dtype=torch.float32)
            cmd_idx = max(0, min(cmd_idx, ego_mode - 1))
            cmd[cmd_idx] = 1.0
        else:
            cmd = ego_fut_cmd
            if not torch.is_tensor(cmd):
                cmd = torch.as_tensor(cmd, dtype=torch.float32, device=device)
            else:
                cmd = cmd.to(device=device).float()
            while cmd.dim() > 1:
                cmd = cmd[0]
            cmd = self._match_last_dim(cmd.unsqueeze(0), ego_mode).squeeze(0)

        if ego_lcf_feat is None:
            lcf = torch.zeros((self.llava_ego_lcf_dim,), device=device, dtype=torch.float32)
        else:
            lcf = ego_lcf_feat
            if not torch.is_tensor(lcf):
                lcf = torch.as_tensor(lcf, dtype=torch.float32, device=device)
            else:
                lcf = lcf.to(device=device).float()
            while lcf.dim() > 1:
                lcf = lcf[0]
            lcf = self._match_last_dim(lcf.unsqueeze(0), self.llava_ego_lcf_dim).squeeze(0)

        token = torch.cat([pred_flat, cmd, lcf], dim=0)
        return token[None, None, :]

    def _build_planning_token_sets(
        self,
        bev_embed,
        bbox_result,
        cmd_idx,
        ego_fut_cmd,
        ego_lcf_feat,
        device,
    ):
        return {
            "bev": self._normalize_bev_tokens(bev_embed, device),
            "agent": self._build_agent_tokens(bbox_result, device),
            "map": self._build_map_tokens(bbox_result, device),
            "ego": self._build_ego_tokens(bbox_result, cmd_idx, ego_fut_cmd, ego_lcf_feat, device),
        }

    def _build_projector(self, in_features, out_features):
        return nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.LayerNorm(out_features),
            nn.GELU(),
            nn.Linear(out_features, out_features),
            nn.LayerNorm(out_features),
        )

    def _project_tokens(self, token_type, tokens, hidden_size, device, dtype):
        if tokens is None or tokens.numel() == 0:
            return None

        if not self.llava_use_projector:
            planning_dims = self._planning_context_dims()
            target_dim = planning_dims[token_type]
            out = self._match_last_dim(
                tokens.to(device=device, dtype=dtype),
                target_dim,
            )
            return out

        in_features = int(tokens.shape[-1])
        if token_type not in self._token_projectors:
            self._token_projectors[token_type] = self._build_projector(
                in_features,
                hidden_size,
            )
        projector = self._token_projectors[token_type]
        first_linear = projector[0]
        if int(first_linear.in_features) != in_features:
            self._token_projectors[token_type] = self._build_projector(in_features, hidden_size)
            projector = self._token_projectors[token_type]
        projector = projector.to(device=device)
        out = projector(tokens.to(device=device, dtype=torch.float32))
        return out.to(dtype=dtype)

    def _encode_planning_prefix(
        self,
        bev_embed,
        bbox_result,
        cmd_idx,
        ego_fut_cmd,
        ego_lcf_feat,
        device,
        dtype,
    ):
        if self._llava_hidden_size is None:
            return None

        token_sets = self._build_planning_token_sets(
            bev_embed=bev_embed,
            bbox_result=bbox_result,
            cmd_idx=cmd_idx,
            ego_fut_cmd=ego_fut_cmd,
            ego_lcf_feat=ego_lcf_feat,
            device=device,
        )
        prefix_chunks = []
        for token_type in ["bev", "agent", "map", "ego"]:
            raw_tokens = token_sets[token_type]
            proj_tokens = self._project_tokens(
                token_type=token_type,
                tokens=raw_tokens,
                hidden_size=self._llava_hidden_size,
                device=device,
                dtype=dtype,
            )
            if proj_tokens is None:
                continue

            if self.llava_use_planning_adapter:
                adapter = self._planning_adapters[token_type].to(device=device)
                adapted = adapter(proj_tokens)
            else:
                adapted = proj_tokens
            if token_type in self._planning_type_bias:
                type_bias = self._planning_type_bias[token_type].to(device=device, dtype=dtype)
                adapted = adapted + type_bias
            prefix_chunks.append(adapted)

        if len(prefix_chunks) == 0:
            return None
        return torch.cat(prefix_chunks, dim=1)

    def _summarize_bev(self, bev_embed):
        if bev_embed is None or not torch.is_tensor(bev_embed):
            return "{}"
        feat = bev_embed.detach().float().cpu()
        if feat.numel() == 0:
            return "{}"
        summary = {
            "shape": list(feat.shape),
            "mean": round(float(feat.mean().item()), 6),
            "std": round(float(feat.std().item()), 6),
            "min": round(float(feat.min().item()), 6),
            "max": round(float(feat.max().item()), 6),
        }
        return json.dumps(summary, ensure_ascii=True)

    def _summarize_agents(self, bbox_result):
        scores = bbox_result["scores_3d"].detach().cpu()
        labels = bbox_result["labels_3d"].detach().cpu()
        boxes = bbox_result["boxes_3d"].tensor.detach().cpu()
        if scores.numel() == 0:
            return "[]"
        topk = min(self.llava_max_agents, scores.shape[0])
        order = torch.argsort(scores, descending=True)[:topk]
        items = []
        for idx in order.tolist():
            center = boxes[idx, :2].tolist()
            size = boxes[idx, 3:6].tolist()
            yaw = float(boxes[idx, 6].item())
            score = float(scores[idx].item())
            label = int(labels[idx].item())
            items.append(
                {
                    "label": label,
                    "score": round(score, 4),
                    "center_xy": [round(center[0], 3), round(center[1], 3)],
                    "size_wlh": [round(size[0], 3), round(size[1], 3), round(size[2], 3)],
                    "yaw": round(yaw, 3),
                }
            )
        return json.dumps(items, ensure_ascii=True)

    def _summarize_maps(self, bbox_result):
        scores = bbox_result["map_scores_3d"].detach().cpu()
        labels = bbox_result["map_labels_3d"].detach().cpu()
        points = bbox_result["map_pts_3d"].detach().cpu()
        if scores.numel() == 0:
            return "[]"
        topk = min(self.llava_max_map_vectors, scores.shape[0])
        order = torch.argsort(scores, descending=True)[:topk]
        items = []
        for idx in order.tolist():
            pts = points[idx].reshape(-1, 2)
            p0 = pts[0].tolist()
            p1 = pts[-1].tolist()
            items.append(
                {
                    "label": int(labels[idx].item()),
                    "score": round(float(scores[idx].item()), 4),
                    "start_xy": [round(p0[0], 3), round(p0[1], 3)],
                    "end_xy": [round(p1[0], 3), round(p1[1], 3)],
                }
            )
        return json.dumps(items, ensure_ascii=True)

    def _build_llava_text(self, img_meta, bbox_result, bev_embed, cmd_idx):
        ego_fut_preds = bbox_result["ego_fut_preds"].detach().cpu()
        cmd_idx = max(0, min(cmd_idx, ego_fut_preds.shape[0] - 1))
        baseline_waypoints = ego_fut_preds[cmd_idx].tolist()
        baseline_waypoints = [[round(float(x), 4), round(float(y), 4)] for x, y in baseline_waypoints]

        can_bus = img_meta.get("can_bus", None)
        ego_state = None
        if can_bus is not None:
            ego_state = [round(float(v), 4) for v in can_bus[:8]]

        lines = [
            self.llava_text_template,
            f"BEV_SUMMARY: {self._summarize_bev(bev_embed)}",
            f"EGO_CMD_INDEX: {cmd_idx}",
            f"EGO_STATE(can_bus[:8]): {json.dumps(ego_state, ensure_ascii=True)}",
            f"AGENTS_TOPK: {self._summarize_agents(bbox_result)}",
            f"MAP_TOPK: {self._summarize_maps(bbox_result)}",
            f"BASELINE_DELTA_WAYPOINTS: {json.dumps(baseline_waypoints, ensure_ascii=True)}",
        ]
        return "\n".join(lines)

    def _extract_waypoints(self, text):
        if not text:
            return None

        candidates = [text.strip()]
        dict_match = re.search(r"\{[\s\S]*\}", text)
        if dict_match is not None:
            candidates.append(dict_match.group(0))
        list_match = re.search(r"\[[\s\S]*\]", text)
        if list_match is not None:
            candidates.append(list_match.group(0))

        parsed = None
        for candidate in candidates:
            try:
                obj = json.loads(candidate)
            except Exception:
                continue
            if isinstance(obj, dict) and "waypoints" in obj:
                parsed = obj["waypoints"]
                break
            if isinstance(obj, list):
                parsed = obj
                break

        if parsed is None or not isinstance(parsed, list):
            return None
        if len(parsed) != self.fut_ts:
            return None
        waypoints = []
        for pt in parsed:
            if not isinstance(pt, list) or len(pt) != 2:
                return None
            try:
                x = float(pt[0])
                y = float(pt[1])
            except Exception:
                return None
            waypoints.append([x, y])
        return torch.tensor(waypoints, dtype=torch.float32)

    def _run_llava(self, bev_embed, bbox_result, cmd_idx, ego_fut_cmd=None, ego_lcf_feat=None):
        if not self._lazy_init_llava():
            return {
                "status": "disabled_or_init_failed",
                "error": self._llava_runtime_error,
                "response": None,
                "waypoints": None,
            }

        try:
            tokenizer = self._llava_tokenizer
            model = self._llava_model
            lm_model = self._llava_model.language_model
            model_device, model_dtype = self._get_model_device_dtype()
            if not self._llava_train_modules_initialized or self._llava_plan_head is None:
                return {
                    "status": "runtime_failed",
                    "error": "llava planning head is not initialized",
                    "response": None,
                    "waypoints": None,
                }

            # Keep a minimal prompt token stream; planning information is provided by prefix tokens.
            prompt = self.llava_train_prompt
            model_inputs = tokenizer(prompt, return_tensors="pt")
            input_ids = model_inputs["input_ids"].to(model_device)
            attention_mask = model_inputs["attention_mask"].to(model_device)
            text_embeds = model.get_input_embeddings()(input_ids).to(dtype=model_dtype)

            prefix_embeds = self._encode_planning_prefix(
                bev_embed=bev_embed,
                bbox_result=bbox_result,
                cmd_idx=cmd_idx,
                ego_fut_cmd=ego_fut_cmd,
                ego_lcf_feat=ego_lcf_feat,
                device=model_device,
                dtype=model_dtype,
            )
            if prefix_embeds is not None and prefix_embeds.shape[1] > 0:
                prefix_mask = torch.ones(
                    (attention_mask.shape[0], prefix_embeds.shape[1]),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)
                inputs_embeds = torch.cat([prefix_embeds, text_embeds], dim=1)
            else:
                inputs_embeds = text_embeds
            with torch.no_grad():
                pred = self._decode_llava_hidden_to_plan(
                    lm_model=lm_model,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    batch_size=1,
                    device=model_device,
                )
            cmd_idx = max(0, min(cmd_idx, pred.shape[1] - 1))
            waypoints = pred[0, cmd_idx].detach().cpu().float()
            return {
                "status": "ok",
                "error": None,
                "response": None,
                "waypoints": waypoints,
                "all_modes": pred[0].detach().cpu().float(),
            }
        except Exception as exc:
            return {
                "status": "runtime_failed",
                "error": str(exc),
                "response": None,
                "waypoints": None,
            }

    def _attach_llava_result(self, bbox_result, llava_out, cmd_idx):
        bbox_result["llava_status"] = llava_out["status"]
        bbox_result["llava_error"] = llava_out["error"]
        bbox_result["llava_response"] = llava_out["response"]
        if llava_out["waypoints"] is None:
            bbox_result["llava_waypoints"] = None
            return

        llava_waypoints = llava_out["waypoints"].cpu()
        bbox_result["llava_waypoints"] = llava_waypoints
        if "all_modes" in llava_out and llava_out["all_modes"] is not None:
            bbox_result["llava_waypoints_all_modes"] = llava_out["all_modes"]

        ego_fut_preds = bbox_result["ego_fut_preds"].clone()
        cmd_idx = max(0, min(cmd_idx, ego_fut_preds.shape[0] - 1))
        ego_fut_preds[cmd_idx] = llava_waypoints.to(ego_fut_preds.dtype)
        bbox_result["ego_fut_preds_llava"] = ego_fut_preds
        if self.llava_replace_ego_fut_preds:
            bbox_result["ego_fut_preds"] = ego_fut_preds

    def forward_pts_train(
        self,
        pts_feats,
        gt_bboxes_3d,
        gt_labels_3d,
        map_gt_bboxes_3d,
        map_gt_labels_3d,
        img_metas,
        gt_bboxes_ignore=None,
        map_gt_bboxes_ignore=None,
        prev_bev=None,
        ego_his_trajs=None,
        ego_fut_trajs=None,
        ego_fut_masks=None,
        ego_fut_cmd=None,
        ego_lcf_feat=None,
        gt_attr_labels=None,
    ):
        outs = self.pts_bbox_head(
            pts_feats,
            img_metas,
            prev_bev,
            ego_his_trajs=ego_his_trajs,
            ego_lcf_feat=ego_lcf_feat,
        )
        loss_inputs = [
            gt_bboxes_3d,
            gt_labels_3d,
            map_gt_bboxes_3d,
            map_gt_labels_3d,
            outs,
            ego_fut_trajs,
            ego_fut_masks,
            ego_fut_cmd,
            gt_attr_labels,
        ]
        losses = self.pts_bbox_head.loss(*loss_inputs, img_metas=img_metas)

        if not self.llava_enabled:
            return losses
        if ego_fut_trajs is None or ego_fut_masks is None or ego_fut_cmd is None:
            return losses

        llava_ego_fut_preds, _ = self._forward_llava_plan_train(
            outs=outs,
            ego_fut_cmd=ego_fut_cmd,
            ego_lcf_feat=ego_lcf_feat,
        )
        if llava_ego_fut_preds is None:
            # Keep graph shape stable in DDP even if llava branch init failed.
            self._log_warning_once(
                "llava_plan_train_disabled",
                f"[VADLLaVA] llava_ego_fut_preds is None. init_state={self._llava_init_state}, "
                f"runtime_error={self._llava_runtime_error}",
            )
            losses["loss_llava_plan_reg"] = outs["ego_fut_preds"].sum() * 0.0
            if self.llava_use_plan_constraint_loss:
                losses["loss_llava_plan_bound"] = outs["ego_fut_preds"].sum() * 0.0
                losses["loss_llava_plan_col"] = outs["ego_fut_preds"].sum() * 0.0
                losses["loss_llava_plan_dir"] = outs["ego_fut_preds"].sum() * 0.0
            return losses
        llava_ego_fut_preds = llava_ego_fut_preds.to(
            device=outs["ego_fut_preds"].device,
            dtype=outs["ego_fut_preds"].dtype,
        )

        ego_fut_gt = ego_fut_trajs.squeeze(1)
        ego_fut_masks_s = ego_fut_masks.squeeze(1).squeeze(1)
        ego_fut_cmd_s = ego_fut_cmd.squeeze(1).squeeze(1)

        if self.llava_use_plan_constraint_loss:
            batch, num_agent = outs["all_traj_preds"][-1].shape[:2]
            agent_fut_preds = outs["all_traj_preds"][-1].view(
                batch,
                num_agent,
                self.pts_bbox_head.fut_mode,
                self.pts_bbox_head.fut_ts,
                2,
            )
            agent_fut_cls_preds = outs["all_traj_cls_scores"][-1].view(
                batch,
                num_agent,
                self.pts_bbox_head.fut_mode,
            )
            llava_plan_dict = self.pts_bbox_head.loss_planning(
                llava_ego_fut_preds,
                ego_fut_gt,
                ego_fut_masks_s,
                ego_fut_cmd_s,
                outs["map_all_pts_preds"][-1],
                outs["map_all_cls_scores"][-1].sigmoid(),
                outs["all_bbox_preds"][-1][..., 0:2],
                agent_fut_preds,
                outs["all_cls_scores"][-1].sigmoid(),
                agent_fut_cls_preds.sigmoid(),
            )
            losses["loss_llava_plan_reg"] = llava_plan_dict["loss_plan_reg"] * self.llava_plan_loss_weight
            losses["loss_llava_plan_bound"] = llava_plan_dict["loss_plan_bound"] * self.llava_plan_loss_weight
            losses["loss_llava_plan_col"] = llava_plan_dict["loss_plan_col"] * self.llava_plan_loss_weight
            losses["loss_llava_plan_dir"] = llava_plan_dict["loss_plan_dir"] * self.llava_plan_loss_weight
        else:
            ego_fut_gt_r = ego_fut_gt.unsqueeze(1).repeat(1, llava_ego_fut_preds.shape[1], 1, 1)
            llava_w = ego_fut_cmd_s[..., None, None] * ego_fut_masks_s[:, None, :, None]
            llava_w = llava_w.repeat(1, 1, 1, 2)
            llava_loss_reg = self.pts_bbox_head.loss_plan_reg(
                llava_ego_fut_preds,
                ego_fut_gt_r,
                llava_w,
            )
            losses["loss_llava_plan_reg"] = llava_loss_reg * self.llava_plan_loss_weight

        return losses

    def simple_test_pts(
        self,
        x,
        img_metas,
        gt_bboxes_3d,
        gt_labels_3d,
        prev_bev=None,
        fut_valid_flag=None,
        rescale=False,
        start=None,
        ego_his_trajs=None,
        ego_fut_trajs=None,
        ego_fut_cmd=None,
        ego_lcf_feat=None,
        gt_attr_labels=None,
    ):
        bev_embed, bbox_results, metric_dict = super().simple_test_pts(
            x=x,
            img_metas=img_metas,
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            prev_bev=prev_bev,
            fut_valid_flag=fut_valid_flag,
            rescale=rescale,
            start=start,
            ego_his_trajs=ego_his_trajs,
            ego_fut_trajs=ego_fut_trajs,
            ego_fut_cmd=ego_fut_cmd,
            ego_lcf_feat=ego_lcf_feat,
            gt_attr_labels=gt_attr_labels,
        )

        if not self.llava_enabled or len(bbox_results) == 0:
            return bev_embed, bbox_results, metric_dict

        cmd_idx = self._pick_cmd_idx(ego_fut_cmd)
        llava_out = self._run_llava(
            bev_embed=bev_embed,
            bbox_result=bbox_results[0],
            cmd_idx=cmd_idx,
            ego_fut_cmd=ego_fut_cmd,
            ego_lcf_feat=ego_lcf_feat,
        )
        self._attach_llava_result(bbox_results[0], llava_out, cmd_idx)

        if (
            llava_out["waypoints"] is not None
            and ego_fut_trajs is not None
            and fut_valid_flag is not None
            and gt_bboxes_3d is not None
            and gt_attr_labels is not None
        ):
            with torch.no_grad():
                gt_ego_fut_trajs = ego_fut_trajs[0, 0].detach().cpu().cumsum(dim=-2)
                pred_ego_fut_trajs = llava_out["waypoints"].detach().cpu().cumsum(dim=-2)
                gt_bbox = gt_bboxes_3d[0][0]
                gt_attr = gt_attr_labels[0][0].to("cpu")
                valid_flag = bool(fut_valid_flag[0][0])
                llava_metrics = self.compute_planner_metric_stp3(
                    pred_ego_fut_trajs=pred_ego_fut_trajs[None],
                    gt_ego_fut_trajs=gt_ego_fut_trajs[None],
                    gt_agent_boxes=gt_bbox,
                    gt_agent_feats=gt_attr.unsqueeze(0),
                    fut_valid_flag=valid_flag,
                )
            for key, value in llava_metrics.items():
                metric_dict[f"llava_{key}"] = value

        return bev_embed, bbox_results, metric_dict
