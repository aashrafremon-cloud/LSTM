import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def lstm_step(xt, h_prev, c_prev, params, round_digits=3):

    Wf, Whf, bf = params['forget']
    Wi, Whi, bi = params['input']
    Wc, Whc, bc = params['candidate']
    Wo, Who, bo = params['output']
    
    f_t = round(sigmoid(Wf * xt + Whf * h_prev + bf), round_digits)
    i_t = round(sigmoid(Wi * xt + Whi * h_prev + bi), round_digits)
    c_tilde_t = round(tanh(Wc * xt + Whc * h_prev + bc), round_digits)
    c_t = round(f_t * c_prev + i_t * c_tilde_t, round_digits)
    o_t = round(sigmoid(Wo * xt + Who * h_prev + bo), round_digits)
    h_t = round(o_t * tanh(c_t), round_digits)
    return h_t, c_t, (f_t, i_t, c_tilde_t, o_t)

def main():

    params = {
        'forget': (0.5, 0.1, 0),
        'input': (0.6, 0.2, 0),
        'candidate': (0.7, 0.3, 0),
        'output': (0.8, 0.4, 0)
    }
    h = 0.0
    c = 0.0
    X = [1, 2, 3, 4] 
    print(f"{'Step':<5} {'Input':<6} {'f_t':<8} {'i_t':<8} {'C_tilde':<8} {'C_t':<8} {'o_t':<8} {'h_t':<8}")
    print("-" * 65)
    h_states = []
    for t, xt in enumerate(X, 1):
        h, c, gates = lstm_step(xt, h, c, params)
        f_t, i_t, c_tilde_t, o_t = gates
        h_states.append(h)
        print(f"{t:<5} {xt:<6} {f_t:<8.3f} {i_t:<8.3f} {c_tilde_t:<8.3f} {c:<8.3f} {o_t:<8.3f} {h:<8.3f}")
    Wy = 4
    by = 0
    h4 = h_states[3]
    y_hat = Wy * h4 + by
    print("-" * 65)
    print(f"Final Prediction (y_hat = Wy * h4 + by):")
    print(f"y_hat = {Wy} * {h4:.3f} + {by} = {y_hat:.3f}")

if __name__ == "__main__":
    main()