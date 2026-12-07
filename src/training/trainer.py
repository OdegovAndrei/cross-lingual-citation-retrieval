import pickle
import copy
import argparse
import logging
import torch
import os
import numpy as np
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from torch.optim import AdamW

# resolve importing path
from pathlib import Path
import sys

sys.path.append(str(Path().absolute().parent))
sys.path.append(str(Path().absolute().parent.parent))
sys.path.append(str(Path().absolute()))

from src.utils.helper import prepare_config, Dict2Class, load_json, get_direct_lm_name_and_path, worker_init_fn, \
    load_model, save_model, get_best_model
from src.modules.models import PLMEncoder
from src.modules.losses import TripletLoss, InfoNCELoss
from src.datautils.dataset import MCDataset, MCPairDataset, MCLoader
from src.evaluating.evaluate import do_evaluate
from src.modules.compute_papers_embedding import compute_paper_embeddings
from src.utils.tqdm_logging import Tqdm

logger = logging.getLogger(__name__)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def train_iteration_triplet(_train_para, batch, device, document_encoder, triplet_loss: TripletLoss, optimizer):
    class_label_list = torch.tensor(batch["class_label_list"]).to(device)
    irrelevance_level_list = torch.tensor(batch["irrelevance_level_list"]).to(device)

    doc_embedding = document_encoder(batch)

    loss = triplet_loss(doc_embedding, class_label_list, irrelevance_level_list,
                        _train_para.positive_irrelevance_levels,
                        _train_para.similarity)

    return loss


def train_iteration_infonce(batch, device, document_encoder, infonce_loss: InfoNCELoss):
    query_batch = {
        'batch_contents': batch['query_content'],
        'batch_refs': batch['query_refs'],
    }
    pos_batch = {
        'batch_contents': batch['pos_content'],
        'batch_refs': batch['pos_refs'],
    }

    # Use query prefix for queries, passage prefix for positives (E5/BGE models)
    encoder = document_encoder.module if hasattr(document_encoder, 'module') else document_encoder
    encoder.set_query_mode(True)
    query_embeddings = document_encoder(query_batch)
    encoder.set_query_mode(False)
    pos_embeddings = document_encoder(pos_batch)

    loss = infonce_loss(query_embeddings, pos_embeddings)
    return loss


# Legacy wrapper for backward compatibility
def train_iteration(_train_para, batch, device, document_encoder, triplet_loss: TripletLoss, optimizer):
    loss = train_iteration_triplet(_train_para, batch, device, document_encoder, triplet_loss, optimizer)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def validate_iteration(_train_para, batch, device, document_encoder, triplet_loss):
    class_label_list = torch.tensor(batch["class_label_list"]).to(device)
    irrelevance_level_list = torch.tensor(batch["irrelevance_level_list"]).to(device)

    with torch.no_grad(), autocast(enabled=torch.cuda.is_available()):
        doc_embedding = document_encoder(batch)

        loss = triplet_loss(doc_embedding, class_label_list, irrelevance_level_list,
                            _train_para.positive_irrelevance_levels,
                            _train_para.similarity)
    return loss.item()


def validate_iteration_infonce(batch, device, document_encoder, infonce_loss):
    with torch.no_grad(), autocast(enabled=torch.cuda.is_available()):
        loss = train_iteration_infonce(batch, device, document_encoder, infonce_loss)
    return loss.item()


def is_train_para(_name: str, layers_kept=0, num_hidden_layers=12):
    unfreeze_layers = [f'layer.{idx}' for idx in range(num_hidden_layers)] + ['bert.pooler', 'pooler', 'out.']

    if not layers_kept:
        return 'bert' not in _name and 'encoder' not in _name
    elif layers_kept <= num_hidden_layers + 1:
        unfreeze_layers = unfreeze_layers[-layers_kept - 1:]
        if 'bert' not in _name and 'encoder' not in _name:
            return True
        for one in unfreeze_layers:
            if one in _name:
                return True
        return False
    else:
        raise ValueError(f'Model has only {num_hidden_layers} layers!')


def do_training(_config, _loop_idx: int, _val_metrics: list):
    # prepare parameters
    _paths = Dict2Class(_config.common_path)
    _train_para = Dict2Class(_config.train_para)
    _model_para = Dict2Class(_config.model_para)

    # Determine loss type (default: triplet for backward compatibility)
    loss_type = getattr(_train_para, 'loss_type', 'triplet')
    use_infonce = (loss_type == 'infonce')

    # Gradient accumulation (default: 1 = no accumulation)
    grad_accum_steps = getattr(_train_para, 'gradient_accumulation_steps', 1)

    # LR scheduler config
    use_lr_scheduler = getattr(_train_para, 'use_lr_scheduler', False)
    warmup_steps = getattr(_train_para, 'warmup_steps', 500)

    gpu_list = list(range(0, _config.n_device))
    if _config.gpu_list is not None:
        assert len(_config.gpu_list) == _config.n_device
    else:
        _config.gpu_list = np.arange(_config.n_device).tolist()
    device = torch.device("cuda:%d" % (_config.gpu_list[0]) if (torch.cuda.is_available() and len(_config.gpu_list) > 0)
                          else "cpu")

    logger.info(f'Now running training loop {_loop_idx}/{_train_para.num_training_loop - 1} (loss={loss_type})')

    # corpus and board_writer
    writer_train = SummaryWriter(f'{_paths.board_folder}train_loop{_loop_idx}')

    # build model frame
    plm_name, plm_path = get_direct_lm_name_and_path(_config)
    if plm_name and plm_path:
        document_encoder = PLMEncoder(plm_path=plm_path, embed_dim=_model_para.embed_dim,
                                      max_length=_model_para.max_seq_len,
                                      device=device, way_ref=_model_para.way_ref,
                                      with_linear=_model_para.with_linear,
                                      ratio_ref=_model_para.ratio_ref,
                                      model_name=plm_name)
        plm_tokenizer = AutoTokenizer.from_pretrained(plm_path)
    else:
        raise ValueError('No specific pretrained language model is selected in config!')

    # data and dataloader — different dataset class depending on loss type
    if use_infonce:
        infonce_batch_size = getattr(_train_para, 'infonce_batch_size', 16)

        train_dataset = MCPairDataset(name=_config.dataset,
                                      config=_config,
                                      split='train',
                                      tokenizer=plm_tokenizer,
                                      max_seq_len=_model_para.max_seq_len,
                                      max_num_ref=_model_para.max_num_ref,
                                      paper_batch_size=_config.paper_batch_size)
        train_dataloader = MCLoader(train_dataset,
                                    batch_size=infonce_batch_size,
                                    shuffle=True,
                                    worker_init_fn=worker_init_fn,
                                    num_workers=_config.num_workers,
                                    drop_last=True,
                                    pin_memory=True)

        # Val dataset still uses MCPairDataset for loss computation
        val_dataset = MCPairDataset(name=_config.dataset,
                                    config=_config,
                                    split='val',
                                    tokenizer=plm_tokenizer,
                                    max_seq_len=_model_para.max_seq_len,
                                    max_num_ref=_model_para.max_num_ref,
                                    paper_batch_size=_config.paper_batch_size)
        val_dataloader = MCLoader(val_dataset,
                                  batch_size=infonce_batch_size,
                                  shuffle=True,
                                  worker_init_fn=worker_init_fn,
                                  num_workers=_config.num_workers,
                                  drop_last=True,
                                  pin_memory=True)
    else:
        train_dataset = MCDataset(name=_config.dataset,
                                  config=_config,
                                  split='train',
                                  tokenizer=plm_tokenizer,
                                  max_seq_len=_model_para.max_seq_len,
                                  max_num_ref=_model_para.max_num_ref,
                                  max_n_sample=_train_para.max_n_sample,
                                  max_n_positive=_train_para.max_n_positive,
                                  max_n_hard_negative=_train_para.max_n_hard_negative,
                                  max_n_easy_negative=_train_para.max_n_easy_negative,
                                  paper_batch_size=_config.paper_batch_size)
        train_dataloader = MCLoader(train_dataset,
                                    batch_size=_train_para.n_query_per_batch,
                                    shuffle=True,
                                    worker_init_fn=worker_init_fn,
                                    num_workers=_config.num_workers,
                                    drop_last=True,
                                    pin_memory=True)

        val_dataset = MCDataset(name=_config.dataset,
                                config=_config,
                                split='val',
                                tokenizer=plm_tokenizer,
                                max_seq_len=_model_para.max_seq_len,
                                max_num_ref=_model_para.max_num_ref,
                                max_n_sample=_train_para.max_n_sample,
                                max_n_positive=_train_para.max_n_positive,
                                max_n_hard_negative=_train_para.max_n_hard_negative,
                                max_n_easy_negative=_train_para.max_n_easy_negative,
                                paper_batch_size=_config.paper_batch_size)
        val_dataloader = MCLoader(val_dataset,
                                  batch_size=_train_para.n_query_per_batch,
                                  shuffle=True,
                                  worker_init_fn=worker_init_fn,
                                  num_workers=_config.num_workers,
                                  drop_last=True,
                                  pin_memory=True)

    # We also need a MCDataset-compatible dataset for embedding computation & evaluation
    # (MCPairDataset has the same paper_batches() and pid2info, so it works)
    eval_dataset = train_dataset

    # restore most recent checkpoint
    if _train_para.restore_old_checkpoint:
        ckpt, ckpt_path = load_model(_paths.model_folder, return_ckpt_name=True)
    else:
        ckpt = None
    # load before stored model state
    if ckpt is not None:
        document_encoder.load_state_dict(ckpt["document_encoder"])
        logger.info(f"Model restored from {ckpt_path}")

    # move to device
    document_encoder.to(device)

    # Detect number of hidden layers from model config
    _encoder = document_encoder.module if hasattr(document_encoder, 'module') else document_encoder
    num_hidden_layers = _encoder.bert_encoder.config.num_hidden_layers

    # multi-gpus
    if device.type == "cuda" and _config.n_device > 1:
        document_encoder = nn.DataParallel(document_encoder, _config.gpu_list)
        model_parameters = [(name, par) for name, par in document_encoder.module.named_parameters() if
                            is_train_para(name, _model_para.num_kept_layers, num_hidden_layers) and par.requires_grad]
    else:
        model_parameters = [(name, par) for name, par in document_encoder.named_parameters() if
                            is_train_para(name, _model_para.num_kept_layers, num_hidden_layers) and par.requires_grad]
    print(f"Parameters to train: ", '\n'.join([one[0] for one in model_parameters]))

    # optimizer
    optimizer = AdamW([one[1] for one in model_parameters], lr=_train_para.initial_learning_rate,
                      weight_decay=_train_para.l2_weight)

    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        logger.info("optimizer restored!")

    use_amp = torch.cuda.is_available()
    scaler = GradScaler(enabled=use_amp)
    if ckpt is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
        logger.info("scaler restored!")

    current_batch = 0
    if ckpt is not None:
        current_batch = ckpt["current_batch"]
        logger.info("current_batch restored!")

    # LR scheduler — count optimizer steps, not iteration steps
    scheduler = None
    if use_lr_scheduler:
        total_optimizer_steps = _train_para.max_num_iterations // grad_accum_steps
        warmup_optimizer_steps = warmup_steps // grad_accum_steps
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_optimizer_steps,
            num_training_steps=total_optimizer_steps
        )
        logger.info(f"LR scheduler: cosine with {warmup_optimizer_steps} warmup steps, {total_optimizer_steps} total optimizer steps")

    # Zero gradients before training loop
    optimizer.zero_grad()

    running_losses = []

    # Create loss function
    if use_infonce:
        temperature = getattr(_train_para, 'infonce_temperature', 0.05)
        loss_fn = InfoNCELoss(temperature=temperature)
        logger.info(f"Using InfoNCE loss with temperature={temperature}, batch_size={getattr(_train_para, 'infonce_batch_size', 16)}")
    else:
        loss_fn = TripletLoss(_train_para.base_margin)

    for count in Tqdm.tqdm(range(_train_para.max_num_iterations)):
        current_batch += 1
        already_saved = False
        document_encoder.train()

        batch = train_dataloader.get_next()

        with autocast(enabled=use_amp):
            if use_infonce:
                loss = train_iteration_infonce(batch, device, document_encoder, loss_fn)
            else:
                loss = train_iteration_triplet(_train_para, batch, device, document_encoder, loss_fn, optimizer)

        # Scale loss for gradient accumulation
        scaled_loss = loss / grad_accum_steps
        scaler.scale(scaled_loss).backward()

        if (count + 1) % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

        running_losses.append(loss.item())
        writer_train.add_scalar('train_loss', loss.item(), _loop_idx * _train_para.max_num_iterations + count)
        writer_train.add_scalar('train_loss_mean', np.mean(running_losses),
                                _loop_idx * _train_para.max_num_iterations + count)
        if scheduler is not None:
            writer_train.add_scalar('learning_rate', scheduler.get_last_lr()[0],
                                    _loop_idx * _train_para.max_num_iterations + count)

        if current_batch % _train_para.print_every == 0:
            lr_str = f", lr={scheduler.get_last_lr()[0]:.2e}" if scheduler else ""
            logger.info("[batch: %05d] Training loss: %.4f%s" % (current_batch, np.mean(running_losses), lr_str))
            os.system("nvidia-smi > %s/gpu_usage.log" % (_paths.log_folder))
            running_losses = []

        if _train_para.validate_every is not None and current_batch % _train_para.validate_every == 0:
            running_losses_val = []
            for _ in range(_train_para.num_validation_iterations):
                batch = val_dataloader.get_next()
                if use_infonce:
                    val_loss = validate_iteration_infonce(batch, device, document_encoder, loss_fn)
                else:
                    val_loss = validate_iteration(_train_para, batch, device, document_encoder, loss_fn)
                running_losses_val.append(val_loss)
            logger.info("[batch: %05d] Validation loss: %.4f" % (current_batch, np.mean(running_losses_val)))

            save_model({
                "current_batch": current_batch,
                "document_encoder": document_encoder,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict()
            }, _paths.model_folder + "/model_batch_%d.pt" % (current_batch), _train_para.max_num_checkpoints)
            already_saved = True

            writer_train.add_scalar('val_loss_mean', np.mean(running_losses_val),
                                    _loop_idx * _train_para.max_num_iterations + count)

            compute_paper_embeddings(_config=_config, dataset=eval_dataset, _model=document_encoder, _print=False)

            temp_val_metric = do_evaluate(_config=_config, _dataset=val_dataset, _print=False,
                                          _save_predications=False)

            temp_val_metric['val_loss'] = np.mean(running_losses_val)
            val_metric = {
                'metrics': temp_val_metric,
                'ckpt_name': _paths.model_folder + "/model_batch_%d.pt" % (current_batch)
            }
            logger.info(val_metric)
            _val_metrics.append(val_metric)

            best_ckpt = get_best_model(_val_metrics)
            if 'model_best.pt' not in os.listdir(_paths.model_folder) or f'model_batch_{current_batch}.pt' in best_ckpt:
                save_model({
                    "current_batch": current_batch,
                    "document_encoder": document_encoder,
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict()
                }, _paths.best_model_path, _train_para.max_num_checkpoints)
                logger.info(f"Wrote: model_best.pt at batch-{current_batch}")

        if not already_saved and current_batch % _train_para.save_every == 0:
            save_model({
                "current_batch": current_batch,
                "document_encoder": document_encoder,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict()
            }, _paths.model_folder + "/model_batch_%d.pt" % (current_batch), _train_para.max_num_checkpoints)
            already_saved = True
            logger.info(f"Wrote: model_batch_{current_batch}.pt")

    # Flush any residual accumulated gradients
    if _train_para.max_num_iterations % grad_accum_steps != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    return document_encoder


if __name__ == "__main__":
    pass
