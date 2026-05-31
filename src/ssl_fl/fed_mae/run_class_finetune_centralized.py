# --------------------------------------------------------
# Centralized fine-tuning baseline for LeafNetBinary5
# (keeps model + preprocessing consistent with Fed-MAE codebase)
# --------------------------------------------------------

import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import timm
assert timm.__version__ == "0.3.2"  # version check

import os
import sys
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)

import fed_mae.models_vit as models_vit
from fed_mae.engine_for_finetuning import train_one_epoch
import util.misc as misc
from util.FedAvg_utils import Partial_Client_Selection, valid
from util.data_utils import DatasetFLFinetune
from util.start_config import print_options


def get_args():
    parser = argparse.ArgumentParser('Centralized fine-tuning (baseline)', add_help=False)

    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--accum_iter', default=1, type=int)
    parser.add_argument('--save_ckpt_freq', default=1, type=int)

    # Model parameters
    parser.add_argument('--model_name', default='mae', type=str)
    parser.add_argument('--model', default='vit_large_patch16', type=str, metavar='MODEL')
    parser.add_argument('--input_size', default=224, type=int)
    parser.add_argument('--drop_path', type=float, default=0.1)
    parser.add_argument('--global_pool', action='store_true')
    parser.set_defaults(global_pool=True)
    parser.add_argument('--cls_token', action='store_false', dest='global_pool')

    # Optimizer / schedule (same style as FedAvg finetune)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--lr', type=float, default=None, metavar='LR')
    parser.add_argument('--blr', type=float, default=3e-3, metavar='LR')
    parser.add_argument('--layer_decay', type=float, default=0.75)
    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR')
    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N')
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM')

    # Augmentation params (kept for compatibility; default matches FedAvg script)
    parser.add_argument('--color_jitter', type=float, default=None)
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1')
    parser.add_argument('--smoothing', type=float, default=0.1)
    parser.add_argument('--reprob', type=float, default=0.25)
    parser.add_argument('--remode', type=str, default='pixel')
    parser.add_argument('--recount', type=int, default=1)
    parser.add_argument('--resplit', action='store_true', default=False)
    parser.add_argument('--mixup', type=float, default=0)
    parser.add_argument('--cutmix', type=float, default=0)
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None)
    parser.add_argument('--mixup_prob', type=float, default=1.0)
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5)
    parser.add_argument('--mixup_mode', type=str, default='batch')

    # Dataset parameters
    parser.add_argument('--data_set', default='LeafNet', type=str)
    parser.add_argument('--data_path', required=True, type=str, help='e.g. /.../data/LeafNetBinary5')
    parser.add_argument('--nb_classes', default=2, type=int)
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # Checkpoints / output
    parser.add_argument('--finetune', default='', help='path to pretrain checkpoint (MAE) to finetune from')
    parser.add_argument('--output_dir', required=True, type=str)
    parser.add_argument('--log_dir', default=None, type=str)

    # Runtime
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--epochs', default=20, type=int, help='centralized finetune epochs')
    parser.add_argument('--eval', action='store_true', help='evaluate only')

    # Distributed args kept for misc.init_distributed_mode compatibility
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--local_rank', '--local-rank', default=-1, type=int)
    parser.add_argument('--sync_bn', default=False, action='store_true')
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://')

    # IMPORTANT: make DatasetFLFinetune read centralized split
    parser.add_argument('--split_type', type=str, default='central')
    # Keep FL args for compatibility with shared utility functions
    parser.add_argument('--n_clients', default=1, type=int)
    parser.add_argument('--E_epoch', default=1, type=int)
    parser.add_argument('--max_communication_rounds', default=1, type=int)
    parser.add_argument('--num_local_clients', default=-1, type=int)

    return parser.parse_args()


def main(args, model):
    misc.init_distributed_mode(args)
    device = torch.device(args.device)

    misc.fix_random_seeds(args)
    cudnn.benchmark = True

    # Centralized train uses the single CSV: data_path/central/train.csv
    args.single_client = 'train.csv'

    dataset_train = DatasetFLFinetune(args=args, phase='train')
    dataset_test = DatasetFLFinetune(args=args, phase='test')

    sampler_train = torch.utils.data.RandomSampler(dataset_train)
    sampler_test = torch.utils.data.SequentialSampler(dataset_test)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True
    )
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    # Make centralized run compatible with FL utilities (1 "client": central)
    args.dis_cvs_files = ['central']
    args.clients_with_len = {'central': len(dataset_train)}
    args.best_acc = {'central': 0.0}
    args.current_acc = {'central': 0.0}
    args.current_test_acc = {'central': []}
    args.best_eval_loss = {'central': 9999}

    # Used by engine_for_finetuning.train_one_epoch
    args.global_step_per_client = {'central': 0}
    num_tasks = misc.get_world_size()
    total_batch_size = args.batch_size * args.accum_iter * num_tasks
    steps_per_epoch = max(1, len(dataset_train) // total_batch_size)
    args.t_total = {'central': args.epochs * steps_per_epoch}

    model_all, optimizer_all, criterion_all, loss_scaler_all, mixup_fn_all = Partial_Client_Selection(
        args, model, mode='finetune'
    )
    model_c = model_all['central']
    optimizer = optimizer_all['central']
    criterion = criterion_all['central']
    loss_scaler = loss_scaler_all['central']
    mixup_fn = mixup_fn_all['central']

    if args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    n_parameters = sum(p.numel() for p in model_c.parameters() if p.requires_grad)
    print(f"Centralized finetune parameters: {n_parameters/1e6:.1f}M")

    if args.eval:
        test_stats = valid(args, model_c, data_loader_test)
        print(json.dumps({f'test_{k}': v for k, v in test_stats.items()}, indent=2))
        return

    print("=============== Running centralized fine-tuning ===============")
    start_time = time.time()

    for epoch in range(args.epochs):
        train_stats = train_one_epoch(
            model_c, criterion, data_loader_train, optimizer,
            device, epoch, loss_scaler,
            max_norm=args.clip_grad if args.clip_grad is not None else 0,
            proxy_single_client='central',
            mixup_fn=mixup_fn, log_writer=log_writer, args=args
        )

        test_stats = valid(args, model_c, data_loader_test)

        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            **{f'test_{k}': v for k, v in test_stats.items()},
            'epoch': epoch,
            'n_parameters': n_parameters
        }

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

            if (epoch + 1) % args.save_ckpt_freq == 0:
                model_to_save = model_c.module if hasattr(model_c, 'module') else model_c
                ckpt_path = os.path.join(args.output_dir, f"checkpoint-epoch{epoch}.pth")
                torch.save({'model': model_to_save.state_dict(), 'epoch': epoch, 'args': vars(args)}, ckpt_path)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print(f'Training time {total_time_str}')


if __name__ == '__main__':
    args = get_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.log_dir is None:
        args.log_dir = os.path.join(args.output_dir, "logs")

    model = models_vit.__dict__[args.model](
        num_classes=args.nb_classes,
        drop_path_rate=args.drop_path,
        global_pool=args.global_pool,
    )

    print_options(args, model)
    main(args, model)

