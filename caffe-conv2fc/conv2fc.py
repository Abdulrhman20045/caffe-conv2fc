import caffe
import os
import numpy as np
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Convert convolutional layers into fully connected layers')
    parser.add_argument('--gpu', type=int, default=0, help='GPU id')
    parser.add_argument('--prototxt_in', type=str, required=True, help='Prototxt file with convolutional layers')
    parser.add_argument('--prototxt_out', type=str, required=True, help='Prototxt file with fully connected layers')
    parser.add_argument('--caffemodel_in', type=str, required=True, help='Caffemodel with convolutional layers')
    parser.add_argument('--caffemodel_out', type=str, required=True, help='Output caffemodel with fully connected layers')
    parser.add_argument('--dummymodel', type=str, default='./models/dummy.caffemodel', help='Blank caffemodel')

    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()

    # Set GPU mode
    caffe.set_mode_gpu()
    caffe.set_device(args.gpu)

    # Load networks
    net1 = caffe.Net(args.prototxt_in, args.caffemodel_in, caffe.TEST)
    net2 = caffe.Net(args.prototxt_out, args.dummymodel, caffe.TEST)

    import rz_fcns as rz
    rz.caffe_param_shapes(net1, to_print=True)
    rz.caffe_param_shapes(net2, to_print=True)
    rz.caffe_shapes(net2, to_print=True)

    print("Source model layers:", net1.params.keys())
    print("Target model layers:", net2.params.keys())

    # Copy parameters from conv layers to FC layers
    for layer in net2.params.keys():
        num_blobs = len(net2.params[layer])
        if num_blobs > 0:
            for i in range(num_blobs):
                ndim1 = net1.params[layer][i].data.ndim
                ndim2 = net2.params[layer][i].data.ndim
                print(f'Copying layer {layer}, param blob {i} ({ndim1}-dim => {ndim2}-dim)')
                if ndim1 == ndim2:
                    print('  Same dimensionality...')
                    net2.params[layer][i].data[...] = net1.params[layer][i].data[...]
                else:
                    print('  Different dimensionality...')
                    net2.params[layer][i].data[...] = net1.params[layer][i].data[...].reshape(net2.params[layer][i].data.shape)

    net2.save(args.caffemodel_out)
    print(f'Saving converted model to: {args.caffemodel_out}')

    # Print all arguments
    for arg in vars(args):
        print(f'[{arg}] =', getattr(args, arg))
