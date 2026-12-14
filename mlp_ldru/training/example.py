# Derived from https://github.com/google-deepmind/neural_networks_chomsky_hierarchy
# (Copyright 2024 DeepMind Technologies Limited, Apache License 2.0); modified.
"""Example script to train and evaluate a network."""
import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS'] = '0'
import argparse
import json
from typing import Optional
import logging

import haiku as hk
import jax
import jax.numpy as jnp
# jax.config.update("jax_debug_nans", True)
import numpy as np
import warnings
import sys
import functools

# Suppress the JAX complex casting warning (S5 model)
warnings.filterwarnings("ignore", category=jnp.ComplexWarning)

# Configure logging
logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout,
    force=True
)

from mlp_ldru.training import constants
from mlp_ldru.training import curriculum as curriculum_lib
from mlp_ldru.training import training
from mlp_ldru.models import positional_encodings as pos_encs_lib

import logging
logging.basicConfig(
  format='%(asctime)s %(levelname)-8s %(message)s',
  level=logging.INFO,
  datefmt='%Y-%m-%d %H:%M:%S')

def none_or_str(value):
    if value == 'None':
        return None
    return value
    

def parse_boolean(value):
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("Expected True or False")
    return value.lower() == "true"


class NumpyEncoder(json.JSONEncoder):
  """ Special json encoder for numpy types """
  def default(self, obj):
      if isinstance(obj, np.integer):
          return int(obj)
      elif isinstance(obj, np.floating):
          return float(obj)
      elif isinstance(obj, np.ndarray):
          return obj.tolist()
      return json.JSONEncoder.default(self, obj)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True, type=str)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--mod", default=5, type=int)
parser.add_argument("--n", default=2, type=int)
parser.add_argument("--num_symbols", default=2, type=int)
parser.add_argument("--batch_size", default=256, type=int)
parser.add_argument("--sequence_length", default=40, type=int)
parser.add_argument("--embedding_dim", default=64, type=int)
parser.add_argument("--num_heads", default=4, type=int)
parser.add_argument("--num_t_matrices", default=8, type=int)
parser.add_argument("--num_layers", default=1, type=int)
parser.add_argument("--chunk_size", default=0, type=int)
parser.add_argument("--thickness", default=1, type=int)
parser.add_argument("--lr", default=1e-3, type=float)
parser.add_argument("--dropout_prob", default=0.25, type=float)
parser.add_argument("--steps", default=100_000, type=int)
parser.add_argument("--architecture", default="ldru", type=str)
parser.add_argument("--optimizer", default="amsgrad", type=str)
parser.add_argument("--max_range_test_length", default=500, type=int)
parser.add_argument("--share_weight", nargs="?", const=True, default=False, type=parse_boolean)
parser.add_argument("--operator", default="MLP", type=str, choices=constants.BINARY_OPERATORS.keys())
parser.add_argument("--pad_to_length", action="store_true", help="Whether to pad the input sequences to maximum training length (speeds up overall jit compilation).")
parser.add_argument("--rt_tree_mode", default="mixed", choices=("balanced", "random", "mixed"),
                    help="Tree distribution used for rt_ldru training.")
parser.add_argument("--rt_random_tree_prob", default=0.5, type=float,
                    help="Probability of using a random tree when --rt_tree_mode=mixed.")
parser.add_argument("--rt_eval_tree_mode", default="balanced", choices=("balanced", "random", "mixed"),
                    help="Tree distribution used for rt_ldru range evaluation during training.")
parser.add_argument("--eval_data_path", default=None, type=none_or_str,
                    help="Path to pre-generated evaluation data. If None, will generate on the fly.")
parser.add_argument("--use_tensorboard", default=False, type=bool)
parser.add_argument("--validate", action="store_true", help="Whether to validate the model on a validation batch during training.")
parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=False, help="Whether to save the trained model parameters.")
parser.add_argument("--save-path", default="", type=str)
parser.add_argument("--no-range-eval", dest="compute_full_range_test", action="store_false", help="Whether to compute the full range evaluation (can be slow for large sequence lengths).")
parser.add_argument("--positional_encodings", default="none", type=str)
parser.add_argument("--l2_lambda", default=0.0, type=float, help="L2 regularization strength (default: 0.0).")
args = parser.parse_args()
logging.info(args)

def main() -> None:
  if args.positional_encodings != "none" and args.architecture not in ["transformer_encoder"]:
      logging.warning(
          f"Positional encodings '{args.positional_encodings}' may not be compatible "
          f"with architecture '{args.architecture}'")
      logging.warning("Please double check before proceeding.")
      exit(0)
  elif args.positional_encodings == "none":
      pos_encoding = None
      pos_encoding_params = None
  else:
      pos_encoding = pos_encs_lib.POS_ENC_TABLE.get(args.positional_encodings.upper(), None)
      pos_encoding_params = pos_encs_lib.POS_ENC_PARAMS_TABLE.get(args.positional_encodings.upper(), None)
      if pos_encoding is None:
          raise ValueError(f"Unknown positional encoding: {args.positional_encodings}")
      
  architecture_params = {
    'embedding_dim': args.embedding_dim,
    'dropout_prob': args.dropout_prob,
    "positional_encodings": pos_encoding,
    "positional_encodings_params": pos_encoding_params,
    'num_heads': args.num_heads,
    'share_weight': args.share_weight,
    'use_front_rear_pos': False,
    'num_layers': None if args.num_layers == 0 else args.num_layers,
    'emb_init_scale': 0.02,
    'chunk_size': None if args.chunk_size == 0 else args.chunk_size,
    'thickness': args.thickness,
  }
  if args.architecture in ['ldru', 'rt_ldru']:
    architecture_params['binary_operator'] = constants.BINARY_OPERATORS[args.operator]
  if args.architecture == 'rt_ldru':
    if args.operator != 'MLP':
      raise ValueError("rt_ldru v1 supports only --operator MLP.")
    if not 0.0 <= args.rt_random_tree_prob <= 1.0:
      raise ValueError("--rt_random_tree_prob must be between 0 and 1.")
    architecture_params['tree_mode'] = args.rt_tree_mode
    architecture_params['random_tree_prob'] = args.rt_random_tree_prob
  
  # Instantiate task (some depend on different parameters) 
  curriculum = curriculum_lib.UniformCurriculum(
      values=list(range(1, args.sequence_length + 1)))
  if args.task in ['modular_arithmetic']:
    task = constants.TASK_BUILDERS[args.task](args.mod)
  elif args.task in ['d_n']:
    task = constants.TASK_BUILDERS[args.task](args.n, args.sequence_length)
  elif args.task in ['n_prefix_symbols']:
    task = constants.TASK_BUILDERS[args.task](args.num_symbols, args.n) # n is prefix length
  else:
    task = constants.TASK_BUILDERS[args.task]()

  # Instantiate model and evaluation model (i.e., no dropout) 
  if args.architecture in ['rnn', 'lstm']:
    model = constants.MODEL_BUILDERS[args.architecture](
        output_size=task.output_size,
        hidden_size=architecture_params['embedding_dim'],)
    eval_params = architecture_params.copy()
    eval_params['dropout_prob'] = 0.0  # for eval
    eval_model = constants.MODEL_BUILDERS[args.architecture](
        output_size=task.output_size,
        hidden_size=architecture_params['embedding_dim'],)
  elif args.architecture in ['sdssm']:
    model = constants.MODEL_BUILDERS[args.architecture](
        output_size=task.output_size,
        state_size=architecture_params['embedding_dim'],
        num_transition_matrices=args.num_t_matrices)
    eval_params = architecture_params.copy()
    eval_params['dropout_prob'] = 0.0  # for eval
    eval_model = constants.MODEL_BUILDERS[args.architecture](
        output_size=task.output_size,
        state_size=architecture_params['embedding_dim'],
        num_transition_matrices=args.num_t_matrices)
  else:
    model = constants.MODEL_BUILDERS[args.architecture](
        output_size=task.output_size,
        **architecture_params)
    eval_params = architecture_params.copy()
    eval_params['dropout_prob'] = 0.0  # for eval
    if args.architecture == 'rt_ldru':
      eval_params['tree_mode'] = args.rt_eval_tree_mode
    eval_model = constants.MODEL_BUILDERS[args.architecture](
        output_size=task.output_size,
        **eval_params)

  model = hk.transform(model)
  eval_model = hk.transform(eval_model)

  # Create the loss and accuracy based on the pointwise ones.
  def loss_fn(output, target):
    loss = jnp.mean(jnp.sum(task.pointwise_loss_fn(output, target), axis=-1))
    return loss, {}

  def accuracy_fn(output, target):
    mask = task.accuracy_mask(target)
    return jnp.sum(mask * task.accuracy_fn(output, target)) / jnp.sum(mask)

  # Create the final training parameters.
  training_params = training.ClassicTrainingParams(
      seed=0,
      model_init_seed=args.seed,
      training_steps=args.steps,
      log_frequency=1000,
      l2_lambda=args.l2_lambda,
      length_curriculum=curriculum,
      batch_size=args.batch_size,
      task=task,
      model=model,
      architecture=args.architecture,
      task_str=args.task,
      eval_model=eval_model,
      loss_fn=loss_fn,
      learning_rate=args.lr,
      accuracy_fn=accuracy_fn,
      compute_full_range_test=args.compute_full_range_test,
      max_range_test_length=args.max_range_test_length,
      range_test_total_batch_size=512,
      range_test_sub_batch_size=64,
      architecture_params=architecture_params,
      optimizer=args.optimizer,
      eval_data_path=args.eval_data_path,
      use_tensorboard=args.use_tensorboard,
      validate=args.validate,
      pad_to_max_length=args.pad_to_length,
      )
  
  training_worker = training.TrainingWorker(training_params, use_tqdm=False)
  training_results, eval_results, params = training_worker.run()
  exp_results = {"training": training_results, "evaluation": eval_results}

  if args.save:
      import pickle
      from datetime import datetime
      today = datetime.now()
      today = today.strftime("%H%M%d%m%y")
      exp_name = training_params.task.__class__.__name__
      if exp_name == "D_n":
          exp_name = f"D{training_params.task.n}"
      elif exp_name == "NPrefixSymbols":
          exp_name = f"P{training_params.task.prefix_length}-{training_params.task.num_symbols}"

      if args.architecture in ["ldru", "rt_ldru"]:
          exp_name = f"{exp_name}_{args.architecture}_{args.operator}"
      else:
          exp_name = f"{exp_name}_{args.architecture}"
      model_name = f"{exp_name}_seq{args.sequence_length}_s{args.seed}_params_{today}.pkl"
      if args.save_path is None or args.save_path == "": 
        with open(f'{model_name}', 'wb') as f:
          pickle.dump(params, f)
        with open(
            f"{model_name}_results.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(exp_results, f, cls=NumpyEncoder)
      else:
        save_path = args.save_path
        os.makedirs(save_path, exist_ok=True)
        with open(f'{args.save_path}/{model_name}', 'wb') as f:
          pickle.dump(params, f)
        with open(
            f"{args.save_path}/{model_name}_results.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(exp_results, f, cls=NumpyEncoder)
  # Gather results and print final score.
  if eval_results is None:
    print("No evaluation results found.")
    return
  accuracies = [r['accuracy'] for r in eval_results]
  id_score = np.mean(accuracies[:args.sequence_length])
  print(f'ID Accuracy: {id_score}')
  if args.compute_full_range_test and (args.max_range_test_length > args.sequence_length):
    ood_score = np.mean(accuracies[args.sequence_length:])
    print(f'OOD Accuracy: {ood_score}')

if __name__ == '__main__':
  main()
