import torch.nn as nn
import torch
import time

class res_blk(nn.Module):
  def __init__(self, layer_dims, ks, s):
    super(res_blk, self).__init__()
    p = int((ks - 1) / 2)
    self.conv1 = nn.Conv2d(layer_dims, layer_dims, kernel_size=ks, stride=s, padding=p, padding_mode='reflect')
    self.conv2 = nn.Conv2d(layer_dims, layer_dims, kernel_size=ks, stride=s, padding=p, padding_mode='reflect')
    self.activation = nn.ReLU()

  def forward(self, input):
    out = self.conv1(input)
    out = self.activation(out)
    out = self.conv2(out)

    return input + out
  
class conv_blk(nn.Module):
  def __init__(self, layer_dims, ks, s):
    super(conv_blk, self).__init__()
    p = int((ks - 1) / 2)
    self.conv1 = nn.Conv2d(layer_dims, layer_dims, kernel_size=ks, stride=s, padding=p, padding_mode='reflect')
    self.conv2 = nn.Conv2d(layer_dims, layer_dims, kernel_size=ks, stride=s, padding=p, padding_mode='reflect')
    self.activation = nn.ReLU()

  def forward(self, input):
    out = self.conv1(input)
    out = self.activation(out)
    out = self.conv2(out)
    return out

# Residual blocks
def multi_res_blk(num_res_blk, layer_dims, ks, s, res_block):
  layers = []
  if res_block == "Vanilla":
    for i in range(num_res_blk):
      layers.append(res_blk(layer_dims, ks, s))
  if res_block == "no_skip":
    for i in range(num_res_blk):
      layers.append(conv_blk(layer_dims, ks, s))

  return nn.Sequential(*layers)


# Manipulator
class res_manipulator(nn.Module):
  def __init__(self, args):
    super(res_manipulator, self).__init__()
    layer_dims = args.res_ch_enc
    self.res_num_man = args.res_num_man
    self.conv1 = nn.Conv2d(layer_dims, layer_dims, kernel_size=7, stride=1, padding=3, padding_mode='reflect')
    self.conv2 = nn.Conv2d(layer_dims, layer_dims, kernel_size=3, stride=1, padding=1, padding_mode='reflect')
    if self.res_num_man > 0:
      self.residual = multi_res_blk(self.res_num_man, layer_dims, 3, 1,"Vanilla")
    self.activation = nn.ReLU()

  def forward(self, enc_a, enc_b, amp_factor):
    out = enc_b - enc_a
    out = self.activation(self.conv1(out))
    out *= amp_factor
    out = self.conv2(out)
    if self.res_num_man > 0:
      out = self.residual(out)
    return enc_b + out

# Encoder before tex, shape encoder
class res_encoder(nn.Module):
  def __init__(self, layer_dims=32, num_res_blk=3, res_block='Vanilla', env_conv_kernel='Vanilla', a=16, b=16,timer=False):
    super(res_encoder, self).__init__()
    self.res_num_enc = num_res_blk
    self.timer = timer
    if env_conv_kernel == "Vanilla":
      self.conv1 = nn.Conv2d(3, int(layer_dims / 2), kernel_size = 7, stride = 1, padding = 3, padding_mode = 'reflect')
    elif env_conv_kernel == "3x3":
      self.conv1 = nn.Sequential(
        nn.Conv2d(3, a, kernel_size = 3, stride = 1, padding = 1, padding_mode = 'reflect'),
        nn.ReLU(),
        nn.Conv2d(a, b, kernel_size = 3, stride = 1, padding = 1, padding_mode = 'reflect'),
        nn.ReLU(),
        nn.Conv2d(b, int(layer_dims / 2), kernel_size = 3, stride = 1, padding = 1, padding_mode = 'reflect')
      )
    elif env_conv_kernel == "5x5":
      self.conv1 = nn.Conv2d(3, int(layer_dims / 2), kernel_size = 5, stride = 1, padding = 2, padding_mode = 'reflect')
    else:
      raise ValueError(f"Unsupported encoder kernel: {env_conv_kernel}")
    self.conv2 = nn.Conv2d(int(layer_dims / 2), layer_dims, kernel_size = 3, stride = 2, padding = 1, padding_mode = 'reflect')
    if self.res_num_enc > 0:
      self.residual = multi_res_blk(num_res_blk, layer_dims, 3, 1, res_block)
    self.activation = nn.ReLU()
  def forward(self, x):
    if self.timer:
      start.record()
      out = self.activation(self.conv1(x))
      end.record()
      torch.cuda.synchronize()
      time_list.append(start.elapsed_time(end))

      start.record()
      out = self.activation(self.conv2(out))
      end.record()
      torch.cuda.synchronize()
      time_list.append(start.elapsed_time(end))

      start.record()
      if self.res_num_enc > 0:
        out = self.residual(out)
      end.record()
      torch.cuda.synchronize()
      time_list.append(start.elapsed_time(end))
    else:
      out = self.activation(self.conv1(x))
      out = self.activation(self.conv2(out))     
      if self.res_num_enc > 0:
        out = self.residual(out)

    return out

# Decoder part after upsampling
class res_decoder(nn.Module):
  def __init__(self, layer_dims=64, num_res_blk=9, res_block='Vanilla', dec_conv_kernel='Vanilla', a=32, b=32, timer=False):
    super(res_decoder, self).__init__()
    self.timer = timer
    self.residual = multi_res_blk(num_res_blk, layer_dims, 3, 1, res_block)
    self.up_sample = nn.Upsample(scale_factor = 2, mode = 'nearest')
    self.conv_up_sample= nn.Conv2d(layer_dims,layer_dims,kernel_size=3,stride=1,padding=1,padding_mode = 'reflect')
    self.conv1 = nn.Conv2d(layer_dims, int(layer_dims / 2), kernel_size = 3, stride = 1, padding = 1, padding_mode = 'reflect') ## change
    if dec_conv_kernel == "Vanilla":
      self.conv2 = nn.Conv2d(int(layer_dims / 2), 3, kernel_size = 7, stride = 1, padding = 3, padding_mode = 'reflect') ## change
    elif dec_conv_kernel == "3x3":
      self.conv2 = nn.Sequential(
        nn.Conv2d(int(layer_dims / 2), a, kernel_size = 3, stride = 1, padding = 1, padding_mode = 'reflect'),
        nn.ReLU(),
        nn.Conv2d(a, b, kernel_size = 3, stride = 1, padding = 1, padding_mode = 'reflect'),
        nn.ReLU(),
        nn.Conv2d(b, 3, kernel_size = 3, stride = 1, padding = 1, padding_mode = 'reflect')
      )
    elif dec_conv_kernel == "5x5":
      self.conv2 = nn.Conv2d(int(layer_dims / 2), 3, kernel_size = 5, stride = 1, padding = 2, padding_mode = 'reflect')
    else:
      raise ValueError(f"Unsupported decoder kernel: {dec_conv_kernel}")
    self.activation = nn.ReLU()

  def forward(self, x):
    if self.timer:
      start.record()
      out = self.residual(x)
      end.record()
      torch.cuda.synchronize()
      time_list.append(start.elapsed_time(end))

      start.record()
      out = self.up_sample(out)
      out = self.activation(self.conv_up_sample(out))
      end.record()
      torch.cuda.synchronize()
      time_list.append(start.elapsed_time(end))

      start.record()
      out = self.activation(self.conv1(out))
      end.record()
      torch.cuda.synchronize()
      time_list.append(start.elapsed_time(end))

      start.record()
      out = self.conv2(out)
      end.record()
      torch.cuda.synchronize()
      time_list.append(start.elapsed_time(end))
    else:
      out = self.residual(x)
      out = self.up_sample(out)
      out = self.activation(self.conv_up_sample(out))
      out = self.activation(self.conv1(out))
      out = self.conv2(out)
   
    return out

# magnet
class encoder(nn.Module):
  def __init__(self,args):
    super(encoder, self).__init__()
    # set variables
    self.num_enc_resblk = args.res_num_enc
    self.res_enc_dim = args.res_ch_enc
    self.num_texture_resblk = args.res_num_tex
    self.num_shape_resblk = args.res_num_sha
    self.ch1 = args.enc_ch1
    self.ch2 = args.enc_ch2

    # timer
    self.timer = args.timer

    # set arch type
    self.res_block = args.res_block
    self.enc_conv_kernel = args.enc_conv_kernel

    # set arch
    self.res_encoder = res_encoder(self.res_enc_dim ,self.num_enc_resblk,self.res_block, self.enc_conv_kernel, self.ch1, self.ch2, self.timer)

    self.conv_tex = nn.Conv2d(self.res_enc_dim, self.res_enc_dim, kernel_size = 3, stride = 2, padding = 1, padding_mode = 'reflect') # stride is 2, cause texture_downsample is True, else 1
    self.conv_sha = nn.Conv2d(self.res_enc_dim, self.res_enc_dim, kernel_size = 3, stride = 1, padding = 1, padding_mode = 'reflect')
    if self.num_texture_resblk > 0:
      self.texture_resblk = multi_res_blk(self.num_texture_resblk, self.res_enc_dim, 3, 1,self.res_block)
    if self.num_shape_resblk >0:
      self.shape_resblk = multi_res_blk(self.num_shape_resblk, self.res_enc_dim, 3, 1,self.res_block)

    self.activation = nn.ReLU()

  def forward(self, img):
    if self.timer:
      enc = self.res_encoder(img)
      
      start.record()

      texture_enc = enc
      shape_enc = enc

      # extract texture output
      texture_enc = self.activation(self.conv_tex(texture_enc))
      if self.num_texture_resblk > 0:
        texture_enc = self.texture_resblk(texture_enc)
      # extract shape output
      shape_enc = self.activation(self.conv_sha(shape_enc))
      if self.num_shape_resblk > 0:
        shape_enc = self.shape_resblk(shape_enc)

      end.record()
      torch.cuda.synchronize()
      time_list.append(start.elapsed_time(end))

    else:
      enc = self.res_encoder(img)
      texture_enc = enc
      shape_enc = enc
      # extract texture output
      texture_enc = self.activation(self.conv_tex(texture_enc))
      if self.num_texture_resblk > 0:
        texture_enc = self.texture_resblk(texture_enc)
      # extract shape output
      shape_enc = self.activation(self.conv_sha(shape_enc))
      if self.num_shape_resblk > 0:
        shape_enc = self.shape_resblk(shape_enc)

    return texture_enc, shape_enc

class decoder(nn.Module):
  def __init__(self,args):
    super(decoder, self).__init__()
    # set variables
    self.num_dec_resblk = args.res_num_dec
    self.texture_dims = args.res_ch_enc
    self.shape_dims =args.res_ch_enc
    self.decoder_dims = self.texture_dims + self.shape_dims
    self.ch1 = args.dec_ch1
    self.ch2 = args.dec_ch2
    
    # timer
    self.timer = args.timer

     # set arch type
    self.res_block = args.res_block
    self.dec_conv_kernel = args.dec_conv_kernel

    # set arch
    self.up_sample = nn.Upsample(scale_factor = 2, mode = 'nearest') # when texture representation downsample, activate it
    self.conv_tex_aft_upsample = nn.Conv2d(self.texture_dims, self.texture_dims, kernel_size = 3, stride = 1, padding = 1, padding_mode = 'reflect')
    self.res_decoder = res_decoder(self.decoder_dims, self.num_dec_resblk,self.res_block, self.dec_conv_kernel, self.ch1, self.ch2, self.timer)
    self.activation = nn.ReLU()

  def forward(self, texture_enc, shape_enc):
    if self.timer:
      start.record()
      texture_enc = self.up_sample(texture_enc) # when texture representation downsample, activate it
      texture_enc = self.activation(self.conv_tex_aft_upsample(texture_enc))

      enc = torch.cat((texture_enc, shape_enc), 1)
      end.record()
      torch.cuda.synchronize()
      time_list.append(start.elapsed_time(end))
    else:
      texture_enc = self.up_sample(texture_enc) # when texture representation downsample, activate it
      texture_enc = self.activation(self.conv_tex_aft_upsample(texture_enc))
      enc = torch.cat((texture_enc, shape_enc), 1)
      
    return self.res_decoder(enc)

class magnet(nn.Module):
  def __init__(self,args):
    super(magnet, self).__init__()
    self.encoder = encoder(args)
    self.decoder = decoder(args)
    self.res_manipulator = res_manipulator(args)

    # timer
    self.timer =args.timer

  def forward(self, amplified, image_a, image_b, image_c, amp_factor):
    if self.training :
      texture_amp, _ = self.encoder(amplified)
      texture_a, shape_a = self.encoder(image_a)
      texture_b, shape_b = self.encoder(image_b)
      texture_c, shape_c = self.encoder(image_c)
      out_shape_enc = self.res_manipulator(shape_a, shape_b, amp_factor)
      out = self.decoder(texture_b, out_shape_enc)
      return out, texture_a, texture_c, texture_b, texture_amp, shape_b, shape_c
    else:
      if self.timer:
        global time_list 
        global start
        global end

        time_list = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        texture_a, shape_a = self.encoder(image_a)
        texture_b, shape_b = self.encoder(image_b)

        start.record()
        out_shape_enc = self.res_manipulator(shape_a, shape_b, amp_factor)
        end.record()
        torch.cuda.synchronize()
        time_list.append(start.elapsed_time(end))

        out = self.decoder(texture_b, out_shape_enc)
        return out, time_list

      else:
        texture_amp, _ = self.encoder(amplified)  
        texture_a, shape_a = self.encoder(image_a)
        texture_b, shape_b = self.encoder(image_b)
        texture_c, shape_c = self.encoder(image_c)
        out_shape_enc = self.res_manipulator(shape_a, shape_b, amp_factor)
        out = self.decoder(texture_b, out_shape_enc)
        return out, texture_a, texture_c, texture_b, texture_amp, shape_b, shape_c
