import tensorflow as tf
import numpy as np
from pyDOE import lhs
import time


def make_interface_test_points(n_points=400):
    """椭球界面 2x^2+3y^2+6z^2=1.69 上的独立测试点（Fibonacci球面方向映射）。

    这些点只用于监控界面跳跃误差和通量误差，不参与训练损失。
    """
    n = int(n_points)
    idx = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / n
    rho = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    theta = golden_angle * idx
    a, b, c = np.sqrt(1.69 / 2.0), np.sqrt(1.69 / 3.0), np.sqrt(1.69 / 6.0)
    return np.column_stack([a * rho * np.cos(theta), b * rho * np.sin(theta), c * z]).astype(np.float32)


class PhysicsInformedNN:
    # Initialize the class
    def __init__(self, X_b_train, u_train, xt, x1_train, x2_train,
                 X_test, u_test, layerM, layers1, layers2,
                 lr=0.001, log_every=100, interface_test=None):
        self.log_every = int(log_every)
        self.history = []
        self._header_printed = False
        #边界点及其数据
        self.x_b = X_b_train[:, 0:1]
        self.y_b = X_b_train[:, 1:2]
        self.z_b = X_b_train[:, 2:3]
        self.u_b = u_train
        #界面内部配置点
        self.x_f_1 = x1_train[:, 0:1]
        self.y_f_1 = x1_train[:, 1:2]
        self.z_f_1 = x1_train[:, 2:3]
        # 界面外部配置点
        self.x_f_2 = x2_train[:, 0:1]
        self.y_f_2 = x2_train[:, 1:2]
        self.z_f_2 = x2_train[:, 2:3]
        # 界面配置点
        self.x_t = xt[:, 0:1]
        self.y_t = xt[:, 1:2]
        self.z_t = xt[:, 2:3]
        # 独立界面测试点（只读监控，不进入训练损失）
        if interface_test is None:
            interface_test = make_interface_test_points()
        interface_test = np.asarray(interface_test, dtype=np.float32)
        self.x_it = interface_test[:, 0:1]
        self.y_it = interface_test[:, 1:2]
        self.z_it = interface_test[:, 2:3]
        # 固定解测试集（用于实时数值解相对误差）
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
        self.xt = tf.placeholder(tf.float32, shape=[None, self.x_t.shape[1]])
        self.yt = tf.placeholder(tf.float32, shape=[None, self.y_t.shape[1]])
        self.zt = tf.placeholder(tf.float32, shape=[None, self.z_t.shape[1]])
        self.x_it_ph = tf.placeholder(tf.float32, shape=[None, self.x_it.shape[1]])
        self.y_it_ph = tf.placeholder(tf.float32, shape=[None, self.y_it.shape[1]])
        self.z_it_ph = tf.placeholder(tf.float32, shape=[None, self.z_it.shape[1]])
        self.xte = tf.placeholder(tf.float32, shape=[None, self.x_te.shape[1]])
        self.yte = tf.placeholder(tf.float32, shape=[None, self.y_te.shape[1]])
        self.zte = tf.placeholder(tf.float32, shape=[None, self.z_te.shape[1]])
        self.ute = tf.placeholder(tf.float32, shape=[None, self.u_te.shape[1]])


        self.pred = self.u_pred(self.xt, self.yt, self.zt)
        self.u_b2 = self.net_u(self.xb, self.yb, self.zb) + self.net_u_2(self.xb, self.yb, self.zb)
        self.f_1, self.f_2 = self.net_f(self.x1, self.y1, self.z1, self.x2, self.y2, self.z2)
        self.u_t, self.u_dt, self.exact_jump, self.exact_flux = self.net_dt(self.xt, self.yt, self.zt)
        # 独立测试分支：只用来报告误差，不进入loss/train_op。
        self.test_jump_res, self.test_flux_res, self.test_jump_target, self.test_flux_target = \
            self.net_dt(self.x_it_ph, self.y_it_ph, self.z_it_ph)
        self.rel_jump_error = tf.sqrt(
            tf.reduce_sum(tf.square(self.test_jump_res)) /
            tf.maximum(tf.reduce_sum(tf.square(self.test_jump_target)), 1e-30))
        self.rel_flux_error = tf.sqrt(
            tf.reduce_sum(tf.square(self.test_flux_res)) /
            tf.maximum(tf.reduce_sum(tf.square(self.test_flux_target)), 1e-30))
        self.test_prediction = self.u_pred(self.xte, self.yte, self.zte)
        self.rel_solution_error = tf.linalg.norm(self.test_prediction - self.ute) / tf.linalg.norm(tf.abs(self.ute))
        self.ET = self.rel_solution_error


        self.lossb_2 = tf.reduce_mean(tf.square(self.u_b2 - self.ub))
        self.lossv = tf.reduce_mean(tf.square(self.f_1)) + tf.reduce_mean(tf.square(self.f_2))
        self.loss_t = tf.reduce_mean(tf.square(self.u_t))
        self.loss_dt = tf.reduce_mean(tf.square(self.u_dt))
        self.loss = self.lossb_2 + self.lossv + self.loss_t + self.loss_dt

        self.LR = lr
        self.optimizer_Adam = tf.train.AdamOptimizer(self.LR)
        self.train_op_Adam = self.optimizer_Adam.minimize(self.loss)
        init = tf.global_variables_initializer()
        self.sess.run(init)

        # 训练配点只输出总损失；误差都来自独立测试点。
        self.report_names = ["total_loss", "u_rel_L2", "flux_rel_I1", "jump_rel_I1"]
        self.report_ops = [self.loss, self.rel_solution_error, self.rel_flux_error, self.rel_jump_error]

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
        R = tf.add(tf.matmul(H, weights[2]), biases[2])

        H1 = 2*x**2 + 3*y**2 + 6*z**2 - 1.69
        H1 = tf.sin(tf.add(tf.matmul(H1, weights[0]), biases[0]))

        Q = tf.add(tf.matmul(H, weights[2]), biases[2])
        W = tf.add(tf.matmul(H, weights[4]), biases[4])
        V = tf.add(tf.matmul(H, weights[6]), biases[6])
        A = tf.multiply(tf.sin(tf.multiply(Q, W)), V)
        H = tf.sin(tf.add(tf.matmul(A, weights[7]), biases[7]))
        H = tf.multiply((1-H), H1) + tf.multiply(H, R)

        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y

    def neural_net_2(self, x, y, z, weights, biases):
        X = tf.concat([x, y, z], axis=1)
        H = X
        R = tf.add(tf.matmul(H, weights[2]), biases[2])  # The linear expansion layer is used for dimension matching.

        H1 = 2*x**2 + 3*y**2 + 6*z**2 - 1.69
        H1 = tf.sin(tf.add(tf.matmul(H1, weights[0]), biases[0]))

        Q = tf.add(tf.matmul(H, weights[2]), biases[2])
        W = tf.add(tf.matmul(H, weights[4]), biases[4])
        V = tf.add(tf.matmul(H, weights[6]), biases[6])
        A = tf.multiply(tf.sin(tf.multiply(Q, W)), V)
        H = tf.sin(tf.add(tf.matmul(A, weights[7]), biases[7]))

        H = tf.multiply((1 - H), H1) + tf.multiply(H, R)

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

    def df1(self, x, y, z):
        u = tf.sin(2 * x) * tf.cos(2 * y) * tf.exp(z)
        u_y = tf.gradients(u, y)[0]
        u_x = tf.gradients(u, x)[0]
        u_z = tf.gradients(u, z)[0]

        u_y = u_y * self.b(x, y, z)
        u_x = u_x * self.b(x, y, z)
        u_z = u_z * self.b(x, y, z)

        u_yy = tf.gradients(u_y, y)[0]
        u_xx = tf.gradients(u_x, x)[0]
        u_zz = tf.gradients(u_z, z)[0]
        return u_yy + u_xx + u_zz

    def df2(self, x, y, z):
        u = (16 * ((y - x) / 3) ** 5 - 20 * ((y - x) / 3) ** 3 + 5 * ((y - x) / 3)) * tf.log(x + y + 3) * tf.cos(z)
        u_y = tf.gradients(u, y)[0]
        u_yy = tf.gradients(u_y, y)[0]
        u_x = tf.gradients(u, x)[0]
        u_xx = tf.gradients(u_x, x)[0]
        u_z = tf.gradients(u, z)[0]
        u_zz = tf.gradients(u_z, z)[0]
        return u_yy + u_xx + u_zz

    def b(self,x ,y, z):
        return 10 * (1 + 0.2 * tf.cos(2*np.pi*(x+y))*tf.sin(2*np.pi * (x-y))*tf.cos(z))

    def net_f(self, x, y, z, x2, y2, z2):
        #界面内部
        u_1 = self.net_u(x, y, z) + self.net_u_1(x, y, z)
        u_x = tf.gradients(u_1, x)[0]
        u_y = tf.gradients(u_1, y)[0]
        u_z = tf.gradients(u_1, z)[0]

        u_x = u_x * self.b(x, y, z)
        u_y = u_y * self.b(x, y, z)
        u_z = u_z * self.b(x, y, z)

        u_yy = tf.gradients(u_y, y)[0]
        u_xx = tf.gradients(u_x, x)[0]
        u_zz = tf.gradients(u_z, z)[0]
        f_1 = u_yy + u_xx + u_zz - self.df1(x, y, z)

        #界面外部
        u_2 = self.net_u(x2, y2, z2) + self.net_u_2(x2, y2, z2)
        u_x2 = tf.gradients(u_2, x2)[0]
        u_y2 = tf.gradients(u_2, y2)[0]
        u_z2 = tf.gradients(u_2, z2)[0]

        u_yy2 = tf.gradients(u_y2, y2)[0]
        u_xx2 = tf.gradients(u_x2, x2)[0]
        u_zz2 = tf.gradients(u_z2, z2)[0]
        f_2 = u_yy2 + u_xx2 + u_zz2 - self.df2(x2, y2, z2)
        return f_1, f_2

    def net_dt(self, x, y, z):
        u_1 = tf.sin(2 * x) * tf.cos(2 * y) * tf.exp(z)
        u_2 = (16 * ((y - x) / 3) ** 5 - 20 * ((y - x) / 3) ** 3 + 5 * ((y - x) / 3)) * tf.log(x + y + 3) * tf.cos(z)
        u1 = self.net_u_1(x, y, z)
        u2 = self.net_u_2(x, y, z)
        ut = (u1 - u2) - (u_1 - u_2)

        uy1 = tf.gradients(u_1, y)[0] * self.b(x, y, z)
        ux1 = tf.gradients(u_1, x)[0] * self.b(x, y, z)
        uz1 = tf.gradients(u_1, z)[0] * self.b(x, y, z)
        uy2 = tf.gradients(u_2, y)[0]
        ux2 = tf.gradients(u_2, x)[0]
        uz2 = tf.gradients(u_2, z)[0]

        u_y1 = tf.gradients(u1, y)[0] * self.b(x, y, z)
        u_x1 = tf.gradients(u1, x)[0] * self.b(x, y, z)
        u_z1 = tf.gradients(u1, z)[0] * self.b(x, y, z)
        u_y2 = tf.gradients(u2, y)[0]
        u_x2 = tf.gradients(u2, x)[0]
        u_z2 = tf.gradients(u2, z)[0]

        r = 2 * x ** 2 + 3 * y ** 2 + 6 * z ** 2

        nx = tf.gradients(r, x)[0]  # x方向法向量分量
        ny = tf.gradients(r, y)[0]  # y方向法向量分量
        nz = tf.gradients(r, z)[0]  # z方向法向量分量

        dx = nx / tf.sqrt(nx ** 2 + ny ** 2 + nz ** 2)  # x方向法向量分量
        dy = ny / tf.sqrt(nx ** 2 + ny ** 2 + nz ** 2)  # y方向法向量分量
        dz = nz / tf.sqrt(nx ** 2 + ny ** 2 + nz ** 2)  # z方向法向量分量

        flux_target = (ux1 * dx + uy1 * dy + uz1 * dz) - (ux2 * dx + uy2 * dy + uz2 * dz)
        u_dt = ((u_x1 * dx + u_y1 * dy + u_z1 * dz) - (u_x2 * dx + u_y2 * dy + u_z2 * dz)) - flux_target

        return ut, u_dt, u_1 - u_2, flux_target

    def u_pred(self, x, y, z):
        u1 = self.net_u(x, y, z) + self.net_u_1(x, y, z)
        u2 = self.net_u(x, y, z) + self.net_u_2(x, y, z)
        u = tf.where(2 * x**2 + 3 * y**2 + 6 * z**2 - 1.69 < 0, u1, u2)
        return u

    def callback(self, loss):
        print('Loss:', loss)

    def _print_report_header(self):
        print("=" * 108)
        print("LIVE MONITOR: total_loss on training points; u_rel_L2 on X_test; interface errors on INDEPENDENT test points")
        print("Independent interface test points: {}".format(len(self.x_it)))
        print("  It       | " + " | ".join("{:>13s}".format(n) for n in self.report_names))
        print("-" * 108)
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
        tf_dict = {self.xb: self.x_b, self.yb: self.y_b, self.zb: self.z_b, self.ub: self.u_b,
                   self.x1: self.x_f_1, self.y1: self.y_f_1, self.z1: self.z_f_1,
                   self.x2: self.x_f_2, self.y2: self.y_f_2, self.z2: self.z_f_2,
                   self.xt: self.x_t, self.yt: self.y_t, self.zt: self.z_t,
                   self.x_it_ph: self.x_it, self.y_it_ph: self.y_it, self.z_it_ph: self.z_it,
                   self.xte: self.x_te, self.yte: self.y_te, self.zte: self.z_te, self.ute: self.u_te}
        if not self._header_printed:
            self._print_report_header()
        self._report(0, tf_dict)
        for it in range(1, int(nIter) + 1):
            self.sess.run(self.train_op_Adam, tf_dict)
            if (it % self.log_every == 0) or (it == int(nIter)):
                vals = self._report(it, tf_dict)
                if vals[0] < tresh:  # 与原代码一致：按总损失判断停止
                    print("Stop at iteration {}: total_loss {:.5e} < threshold {:.5e}".format(
                        it, vals[0], tresh))
                    break
        return self.history

    def predict(self, X1):
        u1 = self.sess.run(self.pred, {self.xt: X1[:, 0:1], self.yt: X1[:, 1:2], self.zt: X1[:, 2:3]})
        return u1


if __name__ == "__main__":
    LR = 0.001
    Opt_Niter = 50000 + 1
    Opt_tresh = 2e-32
    LOG_EVERY = 100
    N_INTERFACE_TEST = 400
    K = 20 # k^2 界面点数
    N = 32
    layerM = [3] + [20] * 3 + [1]
    layers1 = ([1] + [N]) + ([3] + [N]) * 3 + [N] * 2 + [1]
    layers2 = ([1] + [N]) + ([3] + [N]) * 3 + [N] * 2 + [1]

    def u_ext(x, y, z):
        u1 = np.sin(2 * x) * np.cos(2 * y) * np.exp(z)
        u2 = (16 * ((y - x)/3) ** 5 - 20 * ((y - x)/3) ** 3 + 5 * ((y - x)/3)) * np.log(x + y + 3) * np.cos(z)
        t = 2 * x ** 2 + 3 * y ** 2 + 6 * z ** 2 - 1.69
        u = np.where(t < 0, u1, u2)
        return u

#界面内外区域配置点
    def z(n: int):
        m = 2 * lhs(3, n) - 1
        x = m[:, 0][:, None]
        y = m[:, 1][:, None]
        z = m[:, 2][:, None]
        # 花瓣内配置点
        x1_x = []
        x1_y = []
        x1_z = []
        # 花瓣外配置点
        x2_x = []
        x2_y = []
        x2_z = []
        for i in range(n):
            if 2*x[i]**2 + 3*y[i]**2 + 6*z[i]**2 - 1.69 < 0:
                x1_x.append(x[i])
                x1_y.append(y[i])
                x1_z.append(z[i])
            else:
                x2_x.append(x[i])
                x2_y.append(y[i])
                x2_z.append(z[i])
        x1_x = np.asarray(x1_x)
        x1_y = np.asarray(x1_y)
        x1_z = np.asarray(x1_z)
        x2_x = np.asarray(x2_x)
        x2_y = np.asarray(x2_y)
        x2_z = np.asarray(x2_z)
        x1_t = np.concatenate([np.concatenate([x1_x, x1_y], axis=1), x1_z], axis=1)
        x2_t = np.concatenate([np.concatenate([x2_x, x2_y], axis=1), x2_z], axis=1)
        return x1_t, x2_t

    #界面
    def r_xy(v, u):
        a = np.sqrt(1.69 / 2)  # x轴半长
        b = np.sqrt(1.69 / 3)  # y轴半长
        c = np.sqrt(1.69 / 6)  # z轴半长
        x = a * np.sin(v) * np.cos(u)
        y = b * np.sin(v) * np.sin(u)
        z = c * np.cos(v)
        return x, y, z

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

    u = np.linspace(0, 2 * np.pi, K)  # 角度 u
    v = np.linspace(0, np.pi, K)
    u, v = np.meshgrid(u, v)
    xt, yt, zt = r_xy(v, u)
    xt, yt, zt = np.reshape(xt, [K^2, 1]), np.reshape(yt, [K^2, 1]), np.reshape(zt, [K^2, 1])
    xs = np.concatenate([xt, yt, zt], axis=1)

    # 外边界精确值
    u_train = u_ext(X_u_train[:, 0][:, None], X_u_train[:, 1][:, None], X_u_train[:, 2][:, None])

    # 测试集
    X_test = 2 * lhs(3, 10000) - 1
    X1_test = X_test[:, 0][:, None]
    X2_test = X_test[:, 1][:, None]
    X3_test = X_test[:, 2][:, None]
    u_test = u_ext(X1_test, X2_test, X3_test)
    X_test = np.concatenate([X1_test, X2_test, X3_test], axis=1)
    # 训练点
    x1_train, x2_train = z(500)

    interface_test_points = make_interface_test_points(N_INTERFACE_TEST)
    model = PhysicsInformedNN(X_u_train, u_train, xs, x1_train, x2_train,
                              X_test, u_test, layerM, layers1, layers2,
                              lr=LR, log_every=LOG_EVERY,
                              interface_test=interface_test_points)
    start_time = time.time()
    history = model.train(Opt_Niter, Opt_tresh)
    elapsed = time.time() - start_time
    print('Training time: %.4f' % (elapsed))
    u_pred = model.predict(X_test)
    RE = np.linalg.norm(u_test - u_pred) / (np.linalg.norm(u_test))
    print('Relative error:', RE)
    ######################################################################
    ############################# Plotting ###############################
    ######################################################################
