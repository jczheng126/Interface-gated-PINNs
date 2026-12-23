import tensorflow as tf
import numpy as np
from pyDOE import lhs
import time
import random
# 固定所有随机种子
random.seed(1234)
np.random.seed(1234)
tf.set_random_seed(1234)


def make_interface_points(n_per_sphere=1024, index_offset=0):
    """在三条球面界面上各生成 n_per_sphere 个黄金角 Fibonacci 球面点。

    n_per_sphere 可为任意正整数，点数不再受角度网格大小的限制。
    index_offset 只改变方位角的起始编号，不改变点数和 z 方向的分层；
    因此对相同的 n_per_sphere 使用不重叠的编号区间，可得到互不重合的两批点。
    返回 [Gamma_1点, Gamma_2点, Gamma_3点]，每个数组形状 (n_per_sphere, 3)。
    """
    centers = np.array([[0.25, 0.25, 0.0],
                        [0.5, -0.25, 0.0],
                        [0.0, -0.25, 0.25]], dtype=np.float64)
    radii = np.array([0.2, 0.15, 0.1], dtype=np.float64)
    n = int(n_per_sphere)
    if n <= 0 or n != n_per_sphere:
        raise ValueError("n_per_sphere must be a positive integer")
    if int(index_offset) != index_offset:
        raise ValueError("index_offset must be an integer")
    idx = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / n
    rho = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    theta = golden_angle * (idx + int(index_offset))
    directions = np.stack([rho * np.cos(theta), rho * np.sin(theta), z], axis=1)
    return [(centers[k] + radii[k] * directions).astype(np.float32) for k in range(3)]


def make_interface_test_points(n_per_sphere=1024, index_offset=0):
    """生成三条界面的独立误差测试点（保留原函数名，默认坐标不变）。"""
    return make_interface_points(n_per_sphere, index_offset=index_offset)


class PhysicsInformedNN:
    # Initialize the class
    def __init__(self, X_b_train, u_train, xt, xt2, xt3,
                 x1_train, x2_train, x3_train, x4_train,
                 X_test, u_test, layerM, layers1, layers2, layers3, layers4,
                 lr=0.001, log_every=1000, interface_test=None):
        # 训练期实时监控设置
        self.log_every = int(log_every)
        self.history = []
        self._header_printed = False
        #边界点及其数据
        self.x_b = X_b_train[:, 0:1]
        self.y_b = X_b_train[:, 1:2]
        self.z_b = X_b_train[:, 2:3]
        self.u_b = u_train
        #界面1
        self.x_f_1 = x1_train[:, 0:1]
        self.y_f_1 = x1_train[:, 1:2]
        self.z_f_1 = x1_train[:, 2:3]
        # 界面外2
        self.x_f_2 = x2_train[:, 0:1]
        self.y_f_2 = x2_train[:, 1:2]
        self.z_f_2 = x2_train[:, 2:3]
        #界面3
        self.x_f_3 = x3_train[:, 0:1]
        self.y_f_3 = x3_train[:, 1:2]
        self.z_f_3 = x3_train[:, 2:3]
        # 界面外部
        self.x_f_4 = x4_train[:, 0:1]
        self.y_f_4 = x4_train[:, 1:2]
        self.z_f_4 = x4_train[:, 2:3]
        # 界面配置点
        self.x_t = xt[:, 0:1]
        self.y_t = xt[:, 1:2]
        self.z_t = xt[:, 2:3]
        self.x_t_2 = xt2[:, 0:1]
        self.y_t_2 = xt2[:, 1:2]
        self.z_t_2 = xt2[:, 2:3]
        self.x_t_3 = xt3[:, 0:1]
        self.y_t_3 = xt3[:, 1:2]
        self.z_t_3 = xt3[:, 2:3]
        # 独立的界面误差测试点：只用于计算监控误差，不进入训练损失。
        if interface_test is None:
            interface_test = make_interface_test_points()
        self.if_test_1 = np.asarray(interface_test[0], dtype=np.float32)
        self.if_test_2 = np.asarray(interface_test[1], dtype=np.float32)
        self.if_test_3 = np.asarray(interface_test[2], dtype=np.float32)

        self.x_te = X_test[:, 0:1]
        self.y_te = X_test[:, 1:2]
        self.z_te = X_test[:, 2:3]
        self.u_te = u_test
        #网络
        self.layers_M = layerM
        self.layers_1 = layers1
        self.layers_2 = layers2

        # Initialize NNs
        self.weights_M, self.biases_M = self.initialize_NN(layerM)
        self.weights_1, self.biases_1 = self.initialize_NN(layers1)
        self.weights_2, self.biases_2 = self.initialize_NN(layers2)
        self.weights_3, self.biases_3 = self.initialize_NN(layers3)
        self.weights_4, self.biases_4 = self.initialize_NN(layers4)


        # tf placeholders and graph
        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True,
                                                     log_device_placement=False))

        self.xb = tf.placeholder(tf.float32, shape=[None, self.x_b.shape[1]])
        self.yb = tf.placeholder(tf.float32, shape=[None, self.y_b.shape[1]])
        self.zb = tf.placeholder(tf.float32, shape=[None, self.z_b.shape[1]])
        self.ub = tf.placeholder(tf.float32, shape=[None, self.u_b.shape[1]])
        self.x1 = tf.placeholder(tf.float32, shape=[None, self.x_f_1.shape[1]])
        self.y1 = tf.placeholder(tf.float32, shape=[None, self.y_f_1.shape[1]])
        self.z1 = tf.placeholder(tf.float32, shape=[None, self.z_f_1.shape[1]])
        self.x2 = tf.placeholder(tf.float32, shape=[None, self.x_f_2.shape[1]])
        self.y2 = tf.placeholder(tf.float32, shape=[None, self.y_f_2.shape[1]])
        self.z2 = tf.placeholder(tf.float32, shape=[None, self.z_f_2.shape[1]])

        self.x3 = tf.placeholder(tf.float32, shape=[None, self.x_f_3.shape[1]])
        self.y3 = tf.placeholder(tf.float32, shape=[None, self.y_f_3.shape[1]])
        self.z3 = tf.placeholder(tf.float32, shape=[None, self.z_f_3.shape[1]])
        self.x4 = tf.placeholder(tf.float32, shape=[None, self.x_f_4.shape[1]])
        self.y4 = tf.placeholder(tf.float32, shape=[None, self.y_f_4.shape[1]])
        self.z4 = tf.placeholder(tf.float32, shape=[None, self.z_f_4.shape[1]])

        self.xt = tf.placeholder(tf.float32, shape=[None, self.x_t.shape[1]])
        self.yt = tf.placeholder(tf.float32, shape=[None, self.y_t.shape[1]])
        self.zt = tf.placeholder(tf.float32, shape=[None, self.z_t.shape[1]])

        self.xt2 = tf.placeholder(tf.float32, shape=[None, self.x_t_2.shape[1]])
        self.yt2 = tf.placeholder(tf.float32, shape=[None, self.y_t_2.shape[1]])
        self.zt2 = tf.placeholder(tf.float32, shape=[None, self.z_t_2.shape[1]])

        self.xt3 = tf.placeholder(tf.float32, shape=[None, self.x_t_3.shape[1]])
        self.yt3 = tf.placeholder(tf.float32, shape=[None, self.y_t_3.shape[1]])
        self.zt3 = tf.placeholder(tf.float32, shape=[None, self.z_t_3.shape[1]])

        # 评测用占位符（三个界面分别有独立测试点）
        self.x_it1 = tf.placeholder(tf.float32, shape=[None, 1])
        self.y_it1 = tf.placeholder(tf.float32, shape=[None, 1])
        self.z_it1 = tf.placeholder(tf.float32, shape=[None, 1])
        self.x_it2 = tf.placeholder(tf.float32, shape=[None, 1])
        self.y_it2 = tf.placeholder(tf.float32, shape=[None, 1])
        self.z_it2 = tf.placeholder(tf.float32, shape=[None, 1])
        self.x_it3 = tf.placeholder(tf.float32, shape=[None, 1])
        self.y_it3 = tf.placeholder(tf.float32, shape=[None, 1])
        self.z_it3 = tf.placeholder(tf.float32, shape=[None, 1])

        self.xte = tf.placeholder(tf.float32, shape=[None, self.x_te.shape[1]])
        self.yte = tf.placeholder(tf.float32, shape=[None, self.y_te.shape[1]])
        self.zte = tf.placeholder(tf.float32, shape=[None, self.z_te.shape[1]])
        self.ute = tf.placeholder(tf.float32, shape=[None, self.u_te.shape[1]])
        self.ET = tf.linalg.norm(
            (self.u_pred(self.xte, self.yte, self.zte)) - self.ute) / tf.linalg.norm(
            tf.abs(self.ute))

        self.pred = self.u_pred(self.xt, self.yt, self.zt)
        #外边界
        self.u_b4 = self.net_u(self.xb, self.yb, self.zb) + self.net_u_4(self.xb, self.yb, self.zb)

        self.f_1, self.f_2, self.f_3, self.f_4= self.net_f(self.x1, self.y1, self.z1, self.x2, self.y2, self.z2, self.x3, self.y3, self.z3, self.x4, self.y4, self.z4)
        self.u_t, self.u_dt, self.u_t24, self.u_dt24, self.u_t34, self.u_dt34,\
        self.je, self.fe, self.je24, self.fe24, self.je34, self.fe34 = self.net_dt(self.xt, self.yt, self.zt, self.xt2, self.yt2, self.zt2,self.xt3, self.yt3, self.zt3)
        # 上面一组是在训练配点上计算的训练监控量；损失仍只用这一组。
        # 下面一组用独立的界面测试点，只用于报告，不参与反传。
        self.if_test_results = self.net_dt(
            self.x_it1, self.y_it1, self.z_it1,
            self.x_it2, self.y_it2, self.z_it2,
            self.x_it3, self.y_it3, self.z_it3)
        (self.test_je, self.test_fe, self.test_je24, self.test_fe24,
         self.test_je34, self.test_fe34) = self.if_test_results[6:]

        self.lossb_2 = tf.reduce_mean(tf.square(self.u_b4 - self.ub))
        self.lossv = tf.reduce_mean(tf.square(self.f_1)) + tf.reduce_mean(tf.square(self.f_2)) \
                     + tf.reduce_mean(tf.square(self.f_3)) + tf.reduce_mean(tf.square(self.f_4))
        self.loss_t = tf.reduce_mean(tf.square(self.u_t)) + tf.reduce_mean(tf.square(self.u_t24)) + tf.reduce_mean(tf.square(self.u_t34))
        self.loss_dt = tf.reduce_mean(tf.square(self.u_dt)) + tf.reduce_mean(tf.square(self.u_dt24)) + tf.reduce_mean(tf.square(self.u_dt34))
        self.loss = self.lossb_2 + self.lossv + self.loss_t + self.loss_dt

        self.LR = lr
        self.optimizer_Adam = tf.train.AdamOptimizer(self.LR)
        self.train_op_Adam = self.optimizer_Adam.minimize(self.loss)
        init = tf.global_variables_initializer()
        self.sess.run(init)

        # 实时输出字段：训练配点只报告总损失；不再打印边界/PDE/训练跳跃/训练通量的分项损失。
        # 数值解误差使用X_test，界面的通量/跳跃误差使用独立界面测试点。
        self.report_names = [
            "total_loss", "u_rel_L2",
            "flux_rel_I1", "jump_rel_I1",
            "flux_rel_I2", "jump_rel_I2",
            "flux_rel_I3", "jump_rel_I3",
        ]
        self.report_ops = [
            self.loss, self.ET,
            self.test_fe, self.test_je,
            self.test_fe24, self.test_je24,
            self.test_fe34, self.test_je34,
        ]

    def initialize_NN(self, layers):
        weights = []
        biases = []
        num_layers = len(layers)
        for l in range(0, num_layers - 1):
            W = self.xavier_init(size=[layers[l], layers[l + 1]])
            b = tf.Variable(tf.zeros([1, layers[l + 1]], dtype=tf.float32), dtype=tf.float32)
            weights.append(W)
            biases.append(b)
        return weights, biases

    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
        return tf.Variable(tf.truncated_normal([in_dim, out_dim], stddev=xavier_stddev), dtype=tf.float32)


    def neural_net_1(self, x, y, z, weights, biases):
        X = tf.concat([x, y, z], axis=1)
        H = X
        H1 = ((x - 0.25) ** 2 + (y - 0.25) ** 2 + z ** 2 - 0.2 ** 2)
        H1 = tf.sin(tf.add(tf.matmul(H1, weights[0]), biases[0]))

        Q = tf.add(tf.matmul(H, weights[2]), biases[2])
        W = tf.add(tf.matmul(H, weights[4]), biases[4])
        V = tf.add(tf.matmul(H, weights[6]), biases[6])
        A = tf.multiply(tf.sin(tf.multiply(Q, W)), V)
        H = tf.sin(tf.add(tf.matmul(A, weights[7]), biases[7]))

        H = tf.multiply((1 - H), H1) + tf.multiply(H, Q)

        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y


    def neural_net_2(self, x, y, z, weights, biases):
        X = tf.concat([x, y, z], axis=1)
        H = X
        H1 = ((x - 0.5) ** 2 + (y + 0.25) ** 2 + z ** 2 - 0.15 ** 2)
        H1 = tf.sin(tf.add(tf.matmul(H1, weights[0]), biases[0]))

        Q = tf.add(tf.matmul(H, weights[2]), biases[2])
        W = tf.add(tf.matmul(H, weights[4]), biases[4])
        V = tf.add(tf.matmul(H, weights[6]), biases[6])
        A = tf.multiply(tf.sin(tf.multiply(Q, W)), V)
        H = tf.sin(tf.add(tf.matmul(A, weights[7]), biases[7]))
        H = tf.multiply((1 - H), H1) + tf.multiply(H, Q)

        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y


    def neural_net_3(self, x, y, z, weights, biases):
        X = tf.concat([x, y, z], axis=1)
        H = X
        H1 = (x ** 2 + (y + 0.25) ** 2 + (z - 0.25) ** 2 - 0.1 ** 2)
        H1 = tf.sin(tf.add(tf.matmul(H1, weights[0]), biases[0]))

        Q = tf.add(tf.matmul(H, weights[2]), biases[2])
        W = tf.add(tf.matmul(H, weights[4]), biases[4])
        V = tf.add(tf.matmul(H, weights[6]), biases[6])
        A = tf.multiply(tf.sin(tf.multiply(Q, W)), V)
        H = tf.sin(tf.add(tf.matmul(A, weights[7]), biases[7]))
        H = tf.multiply((1 - H), H1) + tf.multiply(H, Q)

        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y

    def neural_net_4(self, x, y, z, weights, biases):
        X = tf.concat([x, y, z], axis=1)
        H = X

        t1 = (x - 0.5) ** 2 + (y - 0.5) ** 2 + z ** 2 - 0.2 ** 2
        t2 = (x - 0.5) ** 2 + (y + 0.25) ** 2 + z ** 2 - 0.15 ** 2
        t3 = x ** 2 + (y + 0.25) ** 2 + (z - 0.25) ** 2 - 0.1 ** 2

        t1 = tf.sin(tf.add(tf.matmul(t1, weights[0]), biases[0]))
        t2 = tf.sin(tf.add(tf.matmul(t2, weights[0]), biases[0]))
        t3 = tf.sin(tf.add(tf.matmul(t3, weights[0]), biases[0]))

        H1 = t1*t2*t3

        Q = tf.add(tf.matmul(H, weights[2]), biases[2])
        W = tf.add(tf.matmul(H, weights[4]), biases[4])
        V = tf.add(tf.matmul(H, weights[6]), biases[6])
        A = tf.multiply(tf.sin(tf.multiply(Q, W)), V)
        H = tf.sin(tf.add(tf.matmul(A, weights[7]), biases[7]))
        H = tf.multiply((1 - H), H1) + tf.multiply(H, Q)

        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y

    def neural_net(self, X, weights, biases):
        num_layers = len(weights) + 1
        H = X
        for l in range(0, num_layers - 2):
            W = weights[l]
            b = biases[l]
            H = tf.sin(tf.add(tf.matmul(H, W), b))
        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y

    def net_u(self, x, y, z):
        u = self.neural_net(tf.concat([x, y, z], 1), self.weights_M, self.biases_M)
        return u

    def net_u_1(self, x, y, z):
        u = self.neural_net_1(x, y, z, self.weights_1, self.biases_1)
        return u

    def net_u_2(self, x, y, z):
        u = self.neural_net_2(x, y, z, self.weights_2, self.biases_2)
        return u

    def net_u_3(self, x, y, z):
        u = self.neural_net_3(x, y, z, self.weights_3, self.biases_3)
        return u

    def net_u_4(self, x, y, z):
        u = self.neural_net_4(x, y, z, self.weights_4, self.biases_4)
        return u

    @staticmethod
    def exact_u_tf(k, x, y, z):
        """图片给出的四个分段精确解（TensorFlow版本）。"""
        if k == 1:
            return tf.exp(x * y * z)
        if k == 2:
            return 0.1 * tf.sin(np.pi * (x + y)) * tf.exp(x * y * z)
        if k == 3:
            return 4.0 * x ** 2 + y ** 2 + 2.0 * z ** 2
        if k == 4:
            return tf.exp(x - z) * tf.cos(0.5 * np.pi * y)
        raise ValueError("unknown subdomain index")

    def df1(self, x, y, z):
        # u1=exp(x*y*z)，Delta u1=exp(x*y*z)(x^2 y^2+x^2 z^2+y^2 z^2)
        return tf.exp(x * y * z) * (
            x ** 2 * y ** 2 + x ** 2 * z ** 2 + y ** 2 * z ** 2)

    def df2(self, x, y, z):
        # u2=0.1*sin(pi(x+y))*exp(x*y*z)
        # Delta u2=exp(x*y*z)*[0.1*sin*sum(x^2y^2)-0.2*pi^2*sin+0.2*pi*cos*z(x+y)]
        s = tf.sin(np.pi * (x + y))
        c = tf.cos(np.pi * (x + y))
        grad_s_sq = x ** 2 * y ** 2 + x ** 2 * z ** 2 + y ** 2 * z ** 2
        return tf.exp(x * y * z) * (
            0.1 * s * grad_s_sq - 0.2 * np.pi ** 2 * s
            + 0.2 * np.pi * c * z * (x + y))

    def df3(self, x, y, z):
        # u3=4x^2+y^2+2z^2，Delta u3=8+2+4=14
        return tf.zeros_like(x) + 14.0

    def df4(self, x, y, z):
        # u4=exp(x-z)*cos(pi*y/2)
        # Delta u4=(2-pi^2/4)*exp(x-z)*cos(pi*y/2)
        return (2.0 - np.pi ** 2 / 4.0) * tf.exp(x - z) * tf.cos(0.5 * np.pi * y)


    def net_f(self, x, y, z, x2, y2, z2, x3, y3, z3, x4, y4, z4):
        #界面内部
        u_1 = self.net_u(x, y, z) + self.net_u_1(x, y, z)
        u_x = tf.gradients(u_1, x)[0]
        u_y = tf.gradients(u_1, y)[0]
        u_z = tf.gradients(u_1, z)[0]

        u_x = u_x * 1
        u_y = u_y * 1
        u_z = u_z * 1

        u_yy = tf.gradients(u_y, y)[0]
        u_xx = tf.gradients(u_x, x)[0]
        u_zz = tf.gradients(u_z, z)[0]
        f_1 = (u_yy + u_xx + u_zz) - self.df1(x, y, z)
        #界面外部
        u_2 = self.net_u(x2, y2, z2) + self.net_u_2(x2, y2, z2)
        u_y2 = tf.gradients(u_2, y2)[0]
        u_yy2 = tf.gradients(u_y2, y2)[0]
        u_x2 = tf.gradients(u_2, x2)[0]
        u_xx2 = tf.gradients(u_x2, x2)[0]
        u_z2 = tf.gradients(u_2, z2)[0]
        u_zz2 = tf.gradients(u_z2, z2)[0]
        f_2 = (u_yy2 + u_xx2 + u_zz2) - self.df2(x2, y2, z2)

        u_3 = self.net_u(x3, y3, z3) + self.net_u_3(x3, y3, z3)
        u_x3 = tf.gradients(u_3, x3)[0]
        u_y3 = tf.gradients(u_3, y3)[0]
        u_z3 = tf.gradients(u_3, z3)[0]

        u_x3 = u_x3 * 1
        u_y3 = u_y3 * 1
        u_z3 = u_z3 * 1

        u_yy3 = tf.gradients(u_y3, y3)[0]
        u_xx3 = tf.gradients(u_x3, x3)[0]
        u_zz3 = tf.gradients(u_z3, z3)[0]
        f_3 = (u_yy3 + u_xx3 + u_zz3) - self.df3(x3, y3, z3)
        # 界面外部
        u_4 = self.net_u(x4, y4, z4) + self.net_u_4(x4, y4, z4)
        u_y4 = tf.gradients(u_4, y4)[0]
        u_yy4 = tf.gradients(u_y4, y4)[0]
        u_x4 = tf.gradients(u_4, x4)[0]
        u_xx4 = tf.gradients(u_x4, x4)[0]
        u_z4 = tf.gradients(u_4, z4)[0]
        u_zz4 = tf.gradients(u_z4, z4)[0]
        f_4 = (u_yy4 + u_xx4 + u_zz4) - self.df4(x4, y4, z4)

        return f_1, f_2, f_3, f_4

    @staticmethod
    def _sphere_outward_normal(x, y, z, cx, cy, cz):
        dx = x - cx
        dy = y - cy
        dz = z - cz
        r = tf.sqrt(tf.square(dx) + tf.square(dy) + tf.square(dz))
        return dx / r, dy / r, dz / r

    @staticmethod
    def _normal_flux_of(u, x, y, z, nx, ny, nz):
        """grad(u) 在单位外法向上的投影，即 alpha=1 时的法向通量。"""
        ux = tf.gradients(u, x)[0]
        uy = tf.gradients(u, y)[0]
        uz = tf.gradients(u, z)[0]
        return ux * nx + uy * ny + uz * nz

    @staticmethod
    def _relative_l2_3d(residual, exact_target):
        num = tf.sqrt(tf.reduce_sum(tf.square(residual)))
        den = tf.sqrt(tf.maximum(tf.reduce_sum(tf.square(exact_target)), 1e-30))
        return num / den

    def net_dt(self, x, y, z, x2, y2, z2, x3, y3, z3):

        # ================= 界面 1：Omega_1 | Omega_4 =================
        # 球心 (0.25,0.25,0)，半径 0.2
        nx1, ny1, nz1 = self._sphere_outward_normal(x, y, z, 0.25, 0.25, 0.0)
        ig1 = self.net_u_1(x, y, z)       # 内侧：仅 IG-NN 1
        ig4_at1 = self.net_u_4(x, y, z)   # 外侧：仅 IG-NN 4
        u1_exact = self.exact_u_tf(1, x, y, z)
        u4_exact_at1 = self.exact_u_tf(4, x, y, z)
        ut = (ig1 - ig4_at1) - (u1_exact - u4_exact_at1)
        exact_flux1 = (self._normal_flux_of(u1_exact, x, y, z, nx1, ny1, nz1))\
                      -self._normal_flux_of(u4_exact_at1, x, y, z, nx1, ny1, nz1)
        u_dt = (self._normal_flux_of(ig1, x, y, z, nx1, ny1, nz1)-
            self._normal_flux_of(ig4_at1, x, y, z, nx1, ny1, nz1)
            - exact_flux1)

        # ================= 界面 2：Omega_2 | Omega_4 =================
        # 球心 (0.5,-0.25,0)，半径 0.15
        nx2, ny2, nz2 = self._sphere_outward_normal(x2, y2, z2, 0.5, -0.25, 0.0)
        ig2 = self.net_u_2(x2, y2, z2)
        ig4_at2 = self.net_u_4(x2, y2, z2)
        u2_exact = self.exact_u_tf(2, x2, y2, z2)
        u4_exact_at2 = self.exact_u_tf(4, x2, y2, z2)
        ut24 = (ig2 - ig4_at2) - (u2_exact - u4_exact_at2)
        exact_flux2 = (self._normal_flux_of(u2_exact, x2, y2, z2, nx2, ny2, nz2)-
            self._normal_flux_of(u4_exact_at2, x2, y2, z2, nx2, ny2, nz2))
        u_dt24 = (self._normal_flux_of(ig2, x2, y2, z2, nx2, ny2, nz2)-
            self._normal_flux_of(ig4_at2, x2, y2, z2, nx2, ny2, nz2)
            - exact_flux2)

        # ================= 界面 3：Omega_3 | Omega_4 =================
        # 球心 (0,-0.25,0.25)，半径 0.1
        nx3, ny3, nz3 = self._sphere_outward_normal(x3, y3, z3, 0.0, -0.25, 0.25)
        ig3 = self.net_u_3(x3, y3, z3)
        ig4_at3 = self.net_u_4(x3, y3, z3)
        u3_exact = self.exact_u_tf(3, x3, y3, z3)
        u4_exact_at3 = self.exact_u_tf(4, x3, y3, z3)
        ut34 = (ig3 - ig4_at3) - (u3_exact - u4_exact_at3)
        exact_flux3 = (self._normal_flux_of(u3_exact, x3, y3, z3, nx3, ny3, nz3)-
            self._normal_flux_of(u4_exact_at3, x3, y3, z3, nx3, ny3, nz3)
            )
        u_dt34 = (self._normal_flux_of(ig3, x3, y3, z3, nx3, ny3, nz3)-
            self._normal_flux_of(ig4_at3, x3, y3, z3, nx3, ny3, nz3)
            - exact_flux3)

        # 相对跳跃误差与相对法向通量误差：分母均为精确跳跃量自身的 L2 范数。
        exact_jump1 = u4_exact_at1 - u1_exact
        exact_jump2 = u4_exact_at2 - u2_exact
        exact_jump3 = u4_exact_at3 - u3_exact

        je = self._relative_l2_3d(ut, exact_jump1)
        fe = self._relative_l2_3d(u_dt, exact_flux1)
        je24 = self._relative_l2_3d(ut24, exact_jump2)
        fe24 = self._relative_l2_3d(u_dt24, exact_flux2)
        je34 = self._relative_l2_3d(ut34, exact_jump3)
        fe34 = self._relative_l2_3d(u_dt34, exact_flux3)

        # 保存三个界面的精确目标，便于检查或另行计算误差。
        self.exact_jump_targets = [exact_jump1, exact_jump2, exact_jump3]
        self.exact_flux_targets = [exact_flux1, exact_flux2, exact_flux3]
        return ut, u_dt, ut24, u_dt24, ut34, u_dt34, je, fe, je24, fe24, je34, fe34

    def u_pred(self, x, y, z):
        u1 = self.net_u(x, y, z) + self.net_u_1(x, y, z)
        u2 = self.net_u(x, y, z) + self.net_u_2(x, y, z)
        u3 = self.net_u(x, y, z) + self.net_u_3(x, y, z)
        u4 = self.net_u(x, y, z) + self.net_u_4(x, y, z)
        t1 = (x - 0.25) ** 2 + (y - 0.25) ** 2 + z ** 2 - 0.2 ** 2
        t2 = (x - 0.5) ** 2 + (y + 0.25) ** 2 + z ** 2 - 0.15 ** 2
        t3 = x ** 2 + (y + 0.25) ** 2 + (z - 0.25) ** 2 - 0.1 ** 2

        u = tf.where(t1 < 0, u1, tf.zeros_like(x)) + tf.where(t2 < 0, u2, tf.zeros_like(x)) \
            + tf.where(t3 < 0, u3, tf.zeros_like(x)) + tf.where(t1 * t2 * t3 >= 0, u4, tf.zeros_like(x))
        return u

    def callback(self, loss):
        print('Loss:', loss)

    def _print_report_header(self):
        print("=" * 214)
        print("LIVE MONITOR: total_loss on training points; u_rel_L2 on X_test; flux/jump errors on INDEPENDENT interface test points")
        print("Independent interface test points per interface: {} (not used in training loss)".format(len(self.if_test_1)))
        print("  It       | " + " | ".join("{:>13s}".format(n) for n in self.report_names))
        print("-" * 214)
        self._header_printed = True

    def _report(self, it, tf_dict):
        if not self._header_printed:
            self._print_report_header()
        vals = self.sess.run(self.report_ops, tf_dict)
        print("{:10d} | ".format(it) + " | ".join("{:13.5e}".format(v) for v in vals))
        record = {"iteration": int(it)}
        record.update({name: float(v) for name, v in zip(self.report_names, vals)})
        self.history.append(record)
        return vals

    def train(self, nIter, tresh):
        tf_dict = {
            self.xb: self.x_b, self.yb: self.y_b, self.zb: self.z_b, self.ub: self.u_b,
            self.x1: self.x_f_1, self.y1: self.y_f_1, self.z1: self.z_f_1,
            self.x2: self.x_f_2, self.y2: self.y_f_2, self.z2: self.z_f_2,
            self.x3: self.x_f_3, self.y3: self.y_f_3, self.z3: self.z_f_3,
            self.x4: self.x_f_4, self.y4: self.y_f_4, self.z4: self.z_f_4,
            self.xt: self.x_t, self.yt: self.y_t, self.zt: self.z_t,
            self.xt2: self.x_t_2, self.yt2: self.y_t_2, self.zt2: self.z_t_2,
            self.xt3: self.x_t_3, self.yt3: self.y_t_3, self.zt3: self.z_t_3,
            self.xte: self.x_te, self.yte: self.y_te, self.zte: self.z_te, self.ute: self.u_te,
            self.x_it1: self.if_test_1[:, 0:1], self.y_it1: self.if_test_1[:, 1:2], self.z_it1: self.if_test_1[:, 2:3],
            self.x_it2: self.if_test_2[:, 0:1], self.y_it2: self.if_test_2[:, 1:2], self.z_it2: self.if_test_2[:, 2:3],
            self.x_it3: self.if_test_3[:, 0:1], self.y_it3: self.if_test_3[:, 1:2], self.z_it3: self.if_test_3[:, 2:3],
        }
        if not self._header_printed:
            self._print_report_header()

        # 迭代 0：初始化解的指标
        self._report(0, tf_dict)
        for it in range(1, int(nIter) + 1):
            self.sess.run(self.train_op_Adam, tf_dict)

            if (it % self.log_every == 0) or (it == int(nIter)):
                vals = self._report(it, tf_dict)
                rel_u_value = vals[1]  # report_ops 中 u_rel_L2 的位置
                if rel_u_value < tresh:
                    print("Stop at iteration {}: relative solution error {:.5e} < threshold {:.5e}".format(
                        it, rel_u_value, tresh))
                    break
        return self.history

    def predict(self, X1):
        u1 = self.sess.run(self.pred, {self.xt: X1[:, 0:1], self.yt: X1[:, 1:2], self.zt: X1[:, 2:3]})
        return u1


    def u123(self, x, y, z):
        u1 = self.net_u_1(x, y, z)
        u2 = self.net_u_2(x, y, z)
        u3 = self.net_u_3(x, y, z)
        u4 = self.net_u_4(x, y, z)
        t1 = (x - 0.25) ** 2 + (y - 0.25) ** 2 + z ** 2 - 0.2 ** 2
        t2 = (x - 0.5) ** 2 + (y + 0.25) ** 2 + z ** 2 - 0.15 ** 2
        t3 = x ** 2 + (y + 0.25) ** 2 + (z - 0.25) ** 2 - 0.1 ** 2
        u = tf.where(t1 < 0, u1, tf.zeros_like(x)) + tf.where(t2 < 0, u2, tf.zeros_like(x)) \
            + tf.where(t3 < 0, u3, tf.zeros_like(x)) + tf.where(t1 * t2 * t3 >= 0, u4, tf.zeros_like(x))
        return u

if __name__ == "__main__":
    LR = 0.001
    Opt_Niter = 100000 + 1
    Opt_tresh = 2e-32
    LOG_EVERY = 1000
    N_INTERFACE_TEST = 1024  # 每条界面的独立误差测试点数（只用于评测，不参与训练）
    N_INTERFACE_TRAIN = 50  # 每条界面的训练点数，可改为任意正整数
    K = 7 #K^2=界面训练点数
    N = 16
    N2 = 16
    N3 = 16
    N4 = 16
    layerM = [3] + [16] * 3 + [1]
    layers1 = [1] + ([N] + [3]) * 3 + [N] * 3 + [1]
    layers2 = [1] + ([N2] + [3]) * 3 + [N2] * 3 + [1]
    layers3 = [1] + ([N3] + [3]) * 3 + [N3] * 3 + [1]
    layers4 = [1] + ([N4] + [3]) * 3 + [N4] * 3 + [1]


    def u_ext(x, y, z):
        # 按论文图片更新的分段精确解
        u1 = np.exp(x * y * z)
        u2 = 0.1 * np.sin(np.pi * (x + y)) * np.exp(x * y * z)
        u3 = 4 * x**2 + y**2 + 2 * z**2
        u4 = np.exp(x - z) * np.cos(0.5 * np.pi * y)
        t1 = (x - 0.25) ** 2 + (y - 0.25) ** 2 + z ** 2 - 0.2 ** 2
        t2 = (x - 0.5) ** 2 + (y + 0.25) ** 2 + z ** 2 - 0.15 ** 2
        t3 = x ** 2 + (y + 0.25) ** 2 + (z - 0.25) ** 2 - 0.1 ** 2
        u = np.where(t1 < 0, u1, np.zeros_like(x)) + np.where(t2 < 0, u2, np.zeros_like(x)) \
            + np.where(t3 < 0, u3, np.zeros_like(x)) + np.where(t1 * t2 * t3 >= 0, u4, np.zeros_like(x))
        return u

#界面内外区域配置点
    def p1(n: int):
        m = 2 * lhs(3, n) - 1
        x = m[:, 0][:, None]
        y = m[:, 1][:, None]
        z = m[:, 2][:, None]
        # t1内配置点
        x1_x = []
        x1_y = []
        x1_z = []
        # t2外配置点
        s = 0
        for i in range(n):
            if (x[i] - 0.25) ** 2 + (y[i] - 0.25) ** 2 + z[i] ** 2 - 0.2 ** 2 < 0:
                x1_x.append(x[i])
                x1_y.append(y[i])
                x1_z.append(z[i])
                s = s + 1
                if s == 100:
                    break
        x1_x = np.asarray(x1_x)
        x1_y = np.asarray(x1_y)
        x1_z = np.asarray(x1_z)
        x1_t = np.concatenate([np.concatenate([x1_x, x1_y], axis=1), x1_z], axis=1)
        return x1_t


    def p2(n: int):
        m = 2 * lhs(3, n) - 1
        x = m[:, 0][:, None]
        y = m[:, 1][:, None]
        z = m[:, 2][:, None]
        # t1内配置点
        x1_x = []
        x1_y = []
        x1_z = []
        # t2外配置点
        s = 0
        for i in range(n):
            if (x[i] - 0.5) ** 2 + (y[i] + 0.25) ** 2 + z[i] ** 2 - 0.15 ** 2 < 0:
                x1_x.append(x[i])
                x1_y.append(y[i])
                x1_z.append(z[i])
                s = s + 1
                if s == 100:
                    break
        x1_x = np.asarray(x1_x)
        x1_y = np.asarray(x1_y)
        x1_z = np.asarray(x1_z)
        x1_t = np.concatenate([np.concatenate([x1_x, x1_y], axis=1), x1_z], axis=1)
        return x1_t

    def p3(n: int):
        m = 2 * lhs(3, n) - 1
        x = m[:, 0][:, None]
        y = m[:, 1][:, None]
        z = m[:, 2][:, None]
        # t1内配置点
        x1_x = []
        x1_y = []
        x1_z = []
        # t2外配置点
        s = 0
        for i in range(n):
            if x[i] ** 2 + (y[i] + 0.25) ** 2 + (z[i]-0.25) ** 2 - 0.1 ** 2 <0:
                x1_x.append(x[i])
                x1_y.append(y[i])
                x1_z.append(z[i])
                s = s + 1
                if s == 100:
                    break
        x1_x = np.asarray(x1_x)
        x1_y = np.asarray(x1_y)
        x1_z = np.asarray(x1_z)
        x1_t = np.concatenate([np.concatenate([x1_x, x1_y], axis=1), x1_z], axis=1)
        return x1_t


    def p4(n: int):
        m = 2 * lhs(3, n) - 1
        x = m[:, 0][:, None]
        y = m[:, 1][:, None]
        z = m[:, 2][:, None]
     # t2外配置点
        x4_x = []
        x4_y = []
        x4_z = []
        for i in range(n):
            if (x[i] - 0.25) ** 2 + (y[i] - 0.25) ** 2 + z[i] ** 2 - 0.2 ** 2>= 0 and \
                    (x[i] - 0.5) ** 2 + (y[i] + 0.25) ** 2 + z[i] ** 2 - 0.15 ** 2 >= 0 and x[i] ** 2 + (y[i] + 0.25) ** 2 + (z[i]-0.25) ** 2 - 0.1 ** 2 >=0:
                 x4_x.append(x[i])
                 x4_y.append(y[i])
                 x4_z.append(z[i])
        x4_x = np.asarray(x4_x)
        x4_y = np.asarray(x4_y)
        x4_z = np.asarray(x4_z)
        x4_t = np.concatenate([np.concatenate([x4_x, x4_y], axis=1), x4_z], axis=1)
        return x4_t

        # 界面
    def r_xy(v, u):
        a = 0.2  # x轴半长
        b = 0.15  # y轴半长
        c = 0.1  # z轴半长
        x1 = 0.25 + a * np.sin(v) * np.cos(u)
        y1 = 0.25 + a * np.sin(v) * np.sin(u)
        z1 = a * np.cos(v)

        x2 = 0.5 + b * np.sin(v) * np.cos(u)
        y2 = -0.25 + b * np.sin(v) * np.sin(u)
        z2 = b * np.cos(v)

        x3 = c * np.sin(v) * np.cos(u)
        y3 = -0.25 + c * np.sin(v) * np.sin(u)
        z3 = 0.25 + c * np.cos(v)

        return x1, y1, z1, x2, y2, z2, x3, y3, z3

    # 外边界配置点
    Nf1 = 100
    X_u_train1 = 2 * lhs(2, Nf1)-1
    X_u_train1 = np.asarray(X_u_train1)
    t1 = np.ones([X_u_train1.shape[0]])[:, None]
    X_u_traine1 = np.concatenate([t1, X_u_train1[:, 0][:, None], X_u_train1[:, 1][:, None]], axis=1)
    X_u_traine2 = np.concatenate([-t1, X_u_train1[:, 0][:, None], X_u_train1[:, 1][:, None]], axis=1)
    X_u_traine3 = np.concatenate([X_u_train1[:, 0][:, None], t1, X_u_train1[:, 1][:, None]], axis=1)
    X_u_traine4 = np.concatenate([X_u_train1[:, 0][:, None], -t1, X_u_train1[:, 1][:, None]], axis=1)
    X_u_traine5 = np.concatenate([X_u_train1[:, 0][:, None], X_u_train1[:, 1][:, None], t1], axis=1)
    X_u_traine6 = np.concatenate([X_u_train1[:, 0][:, None], X_u_train1[:, 1][:, None], -t1], axis=1)
    X_u_train = np.concatenate([X_u_traine1, X_u_traine2, X_u_traine3, X_u_traine4, X_u_traine5, X_u_traine6], axis=0)

    # 界面训练点和独立误差测试点共用 Fibonacci 球面点生成函数。
    # 测试点占编号 [0, N_INTERFACE_TEST)，训练点占其后的编号区间，两批点不重合。
    interface_test_points = make_interface_points(N_INTERFACE_TEST)

    interface_train_points = make_interface_points(
        N_INTERFACE_TRAIN, index_offset=N_INTERFACE_TEST)
    xs, xt2, xt3 = interface_train_points


    # 网格界面点
    # u = np.linspace(0, 2 * np.pi, K)  # 角度 u
    # v = np.linspace(0, np.pi, K)
    # u, v = np.meshgrid(u, v)
    # xt, yt, zt, x2, y2, z2, x3, y3, z3 = r_xy(v, u)
    # xt, yt, zt = np.reshape(xt, [K ** 2, 1]), np.reshape(yt, [K ** 2, 1]), np.reshape(zt, [K ** 2, 1])
    # x2, y2, z2 = np.reshape(x2, [K ** 2, 1]), np.reshape(y2, [K ** 2, 1]), np.reshape(z2, [K ** 2, 1])
    # x3, y3, z3 = np.reshape(x3, [K ** 2, 1]), np.reshape(y3, [K ** 2, 1]), np.reshape(z3, [K ** 2, 1])
    # xs = np.concatenate([xt, yt, zt], axis=1)
    # xt2 = np.concatenate([x2, y2, z2], axis=1)
    # xt3 = np.concatenate([x3, y3, z3], axis=1)

    # 外边界精确值
    u_train = u_ext(X_u_train[:, 0][:, None], X_u_train[:, 1][:, None], X_u_train[:, 2][:, None])

    #测试集
    X_test = 2 * lhs(3, 10000) - 1
    X1_test = X_test[:, 0][:, None]
    X2_test = X_test[:, 1][:, None]
    X3_test = X_test[:, 2][:, None]

    u_test = u_ext(X1_test, X2_test, X3_test)
    X_test = np.concatenate([X1_test, X2_test, X3_test], axis=1)
    # 训练点
    x1_train = p1(70000)
    x2_train = p2(70000)
    x3_train = p3(100000)
    x4_train = p4(700)

    model = PhysicsInformedNN(X_u_train, u_train, xs, xt2, xt3,
                              x1_train, x2_train, x3_train, x4_train,
                              X_test, u_test,
                              layerM, layers1, layers2, layers3, layers4,
                              lr=LR, log_every=LOG_EVERY,
                              interface_test=interface_test_points)
    start_time = time.time()
    history = model.train(Opt_Niter, Opt_tresh)
    elapsed = time.time() - start_time
    print('Training time: %.4f' % (elapsed))
    print("Final errors on independent interface test points:")
    for key in ("flux_rel_I1", "flux_rel_I2", "flux_rel_I3",
                "jump_rel_I1", "jump_rel_I2", "jump_rel_I3"):
        print("  {} = {:.6e}".format(key, history[-1][key]))
    u_pred = model.predict(X_test)

    print(np.linalg.norm(u_pred - u_test) / (np.linalg.norm(u_test)))
    print(np.sqrt(np.mean(np.square(u_test - u_pred))))
    print(np.max(np.abs(u_test - u_pred)))
