import time
import logging
import torch
import os
import torch.distributed as dist
import random

from config import config
from . import task

def init (rank, world_size):
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    return dist.new_group(list(range(world_size)))
    
def uninit ():
    dist.destroy_process_group()


MAX_BIT_SIZE = 32
TTP = 2

def conert_to_bit_array (number):
  bits = []
  
  for bit in range (0, MAX_BIT_SIZE):
    curr_bit = (number >> bit) & 1
    bits.append (curr_bit)
  
  bits.reverse ()
  return bits

def get_random ():
  return random.choice ([0, 1])

def parse ():
  rank = int (os.environ.get("RANK"))
  world_size = int (os.environ.get("WORLD_SIZE"))
  return [rank, world_size]

def get_beavers_triple (rank, group):
  dist.barrier (group)
  tensor = torch.zeros (3, dtype=torch.long)
  if rank == TTP:
    a = random.choice ([0, 1])
    b = random.choice ([0, 1])
    c = a & b
    
    a_1 = random.choice ([0, 1])
    b_1 = random.choice ([0, 1])
    c_1 = random.choice ([0, 1])
    
    a_2 = a ^ a_1
    b_2 = b ^ b_1
    c_2 = c ^ c_1
    
    dist.send (torch.tensor ([a_1, b_1, c_1], dtype=torch.long), dst=0)
    dist.send (torch.tensor ([a_2, b_2, c_2], dtype=torch.long), dst=1)
  else:
    dist.recv (tensor, src=TTP)
    
  dist.barrier (group)
  return tensor.tolist ()
  
  
def binary_split (var, rank, group):
  if rank == 0:
    x = var
    x_B = get_random ()
    x_A = x ^ x_B
  elif rank == 1:
    y = var
    y_A = get_random ()
    y_B = y ^ y_A
  
  
  # x_i_B
  if rank == 0:
    dist.send (torch.tensor ([x_B], dtype=torch.int), dst=1)
  elif rank == 1:
    recv_tensor = torch.zeros (1, dtype=torch.int)
    dist.recv (recv_tensor, src=0)
    x_B = recv_tensor[0].item ()
  
  
  dist.barrier (group)
  
  # y_i_A
  if rank == 1:
    dist.send (torch.tensor ([y_A], dtype=torch.int), dst=0)
  elif rank == 0:
    recv_tensor = torch.zeros (1, dtype=torch.int)
    dist.recv (recv_tensor, src=1)
    y_A = recv_tensor[0].item ()
    
  if rank == 0:
    return x_A, y_A
  if rank == 1:
    return x_B, y_B
  

def share_product (first_number, second_number, a, b, c, rank, group):
  if rank == 0:
    x_A = first_number
    y_A = second_number
    a_A = a
    b_A = b
    c_A = c
    
    d_A = x_A ^ a_A
    e_A = y_A ^ b_A
  elif rank == 1:
    x_B = first_number
    y_B = second_number
    a_B = a
    b_B = b
    c_B = c
    
    d_B = x_B ^ a_B
    e_B = y_B ^ b_B
    
  # d_i_A e_i_A
  if rank == 0:
    dist.send (torch.tensor ([d_A, e_A], dtype=torch.int), dst=1)
  elif rank == 1:
    recv_tensor = torch.zeros (2, dtype=torch.int)
    dist.recv (recv_tensor, src=0)
    d_A = recv_tensor[0].item ()
    e_A = recv_tensor[1].item ()
    
  dist.barrier (group)
  
  if rank == 1:
    dist.send (torch.tensor ([d_B, e_B], dtype=torch.int), dst=0)
  elif rank == 0:
    recv_tensor = torch.zeros (2, dtype=torch.int)
    dist.recv (recv_tensor, src=1)
    d_B = recv_tensor[0].item ()
    e_B = recv_tensor[1].item ()
    
  dist.barrier (group)
  
  answer = 0
  if rank == 0:
    d = d_A ^ d_B
    e = e_A ^ e_B
    z_A = c_A ^ (d & b_A) ^ (e & a_A) ^ (d & e)
    answer = z_A
  elif rank == 1:
    d = d_A ^ d_B
    e = e_A ^ e_B
    z_B = c_B ^ (d & b_B) ^ (e & a_B)
    answer = z_B
    
  return answer


def compare_local (number, rank, calc_group, global_group):
  dist.barrier (global_group)
  # compare 32-bits numbers

  bits = []
  if rank == 0:
    bits = conert_to_bit_array (number)
  elif rank == 1:
    number = number * (-1)
    bits = conert_to_bit_array (number)
    
    
  result_A = 0
  result_B = 0
  prev_p = 0
  p_A = 0
  p_B = 0
  xy = []
  #=============================================================
  for bit in range (MAX_BIT_SIZE - 1, -1, -1):
    # split x_i and y_i
    #if rank == 0:
     # print (f"--------- {bit} ---------")
    dist.barrier (global_group)
    
    if rank == 0:
      x_i_A, y_i_A = binary_split (bits[bit], rank, calc_group)
      #print (f"{rank}: {bits[bit]}: {x_i_A} {y_i_A}")
    elif rank == 1:
      x_i_B, y_i_B = binary_split (bits[bit], rank, calc_group)
      #print (f"{rank}: {bits[bit]} {x_i_B} {y_i_B}")
      
    
    a, b, c = get_beavers_triple (rank, global_group)
    
    dist.barrier (global_group)
    # x AND y
    if rank == 0:
      z_A = share_product (x_i_A, y_i_A, a, b, c, rank, calc_group)
      #print (f"{rank}: share x AND y {z_A}")
    elif rank == 1:
      z_B = share_product (x_i_B, y_i_B, a, b, c, rank, calc_group)
      #print (f"{rank}: share x AND y {z_B}")
      
    dist.barrier (global_group)
    
    a, b, c = get_beavers_triple (rank, global_group)
    
    # p AND (x xor y )
    if rank == 0:
      sum = x_i_A ^ y_i_A
      s_A = share_product (sum, p_A, a, b, c, rank, calc_group)
      p_A = s_A ^ z_A
      
      result_A = prev_p ^ sum
      #print (result_A)
    elif rank == 1:
      sum = x_i_B ^ y_i_B
      s_B = share_product (sum, p_B, a, b, c, rank, calc_group)
      p_B = s_B ^ z_B
      
      result_B = prev_p ^ sum
    
    if rank == 0:
      prev_p = p_A
    elif rank == 1:
      prev_p = p_B
    
    
    dist.barrier (global_group)
  #=============================================================
  
  
  if rank == 0:
    dist.send (torch.tensor ([result_A], dtype=torch.int), dst=1)
  elif rank == 1:
    recv_tensor = torch.zeros (1, dtype=torch.int)
    dist.recv (recv_tensor, src=0)
    result_A = recv_tensor[0].item ()
    
  dist.barrier (global_group)
    
  if rank == 1:
    dist.send (torch.tensor ([result_B], dtype=torch.int), dst=0)
  elif rank == 0:
    recv_tensor = torch.zeros (1, dtype=torch.int)
    dist.recv (recv_tensor, src=1)
    result_B = recv_tensor[0].item ()
    
  if rank == 0:
    print ("a - b = x + y < 0 ? ", result_A ^ result_B)
    
  
  dist.barrier (global_group)
  return result_A ^ result_B
  #  -------  end ----------




@task("compare")
def compare ():
    [rank, world_size] = parse ()
    #  -------------------------
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    global_group = dist.new_group (list(range(world_size)))
    calc_group = dist.new_group([0, 1])
    #  -------  begin ----------
    # compare 32-bits numbers
    # a - b < 0 ?
    dist.barrier (global_group)

    if rank == 0:
      a = 101
      print (f"rank {rank} number is {a}")
      result = compare_local (a, rank, calc_group, global_group)
    elif rank == 1:
      b = 999
      print (f"rank {rank} number is {b}")
      result = compare_local (b, rank, calc_group, global_group)
    else:
      print (f"start TTP as {rank}")
      compare_local (0, rank, calc_group, global_group)
      
    dist.barrier (global_group)
          
    
    
    
    #  -------  end ----------
    dist.destroy_process_group()
    #  -------------------------
    
    
