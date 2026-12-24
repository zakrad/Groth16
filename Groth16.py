from py_ecc.optimized_bn128 import G1, G2, pairing, multiply, add, Z1, Z2, curve_order as q, eq
import galois
import numpy as np
import secrets
import unittest
from typing import NamedTuple

GF = galois.GF(q, primitive_element=5, verify=False)

D = GF([1,2,3,4,5,6])

ZD = galois.Poly.Roots(D, field=GF)

w = GF([1, 2, 3, 5, 9, 4, 13, 6])

mat_A = GF([
    [1, 1, 1, 1, 0, 0, 0, 0],
    [1, 2, 3, 4, 1, 0, 0, 0],
    [2, 1, q-1, 3, 0, 1, 0, 0],
    [1, 0, 2, 0, 1, 1, 1, 0],
    [3, q-1, 1, 1, 0, 0, 2, 1],
    [1, 1, 0, 2, 1, 0, 0, 1]])

mat_B = GF([
    [2, q-1, 1, 1, 0, 0, 0, 0],
    [q-1, 2, 1, 3, 0, 1, 0, 0],
    [3, 1, 2, q-1, 1, 0, 0, 0],
    [2, 0, 1, 1, 0, 1, q-1, 0],
    [1, 1, 1, 0, 2, 0, 1, 0],
    [q-1, 3, 0, 1, 1, 1, 0, 2]])

mat_C = GF([
    [22, 0, 1, 3, 0, 1, 2, 3],
    [10, 20, 10, 20, 50, 50, 5, 30],
    [10, 0, 0, 0, 20, 20, 0, 5],
    [3, 1, 0, 0, 2, 1, 0, 1],
    [9, 50, 50, 30, 50, 2, 50, 0],
    [14, 10, 20, 20, 50, 50, 10, 1]])

# sanity check that the witness works. Not a proof.
assert ((mat_A @ w) * (mat_B @ w) == mat_C @ w).all()

r1cs = (mat_A, mat_B, mat_C)

class QAP(NamedTuple):
    ZD: galois.Poly
    A_polys: list[galois.Poly]
    B_polys: list[galois.Poly]
    C_polys: list[galois.Poly]

def lagrange(vec):
    return galois.lagrange_poly(D, vec)

def r1cs_to_qap(r1cs):
    A_polys = np.apply_along_axis(lagrange, 0, r1cs[0])
    B_polys = np.apply_along_axis(lagrange, 0, r1cs[1])
    C_polys = np.apply_along_axis(lagrange, 0, r1cs[2])
    return QAP(ZD=ZD, A_polys=A_polys, B_polys=B_polys, C_polys=C_polys)

# the QAP is built once here, and used by the setup, the prover and the verifier
qap = r1cs_to_qap(r1cs)

# ---- Trusted Setup ----
alpha = secrets.randbelow(q)
beta = secrets.randbelow(q)
delta = secrets.randbelow(q)
gamma = secrets.randbelow(q)
tau = secrets.randbelow(q)

# generate the Q vector here [Q_i]
def generate_powers_of_tau_ZD_over_delta(tau, delta, degree):
    return [multiply(G1, (tau**i)*int(ZD(GF(tau)))*pow(delta, -1, q)%q) for i in range(degree, -1, -1)]

# works for G1 and G2 points, just specify the generator
# in the second argument
def poly_vec_to_ec_vec(polys, G, tau):
    return [multiply(G, int(poly(tau))) for poly in polys]

# generate the C vector here [C_i]
# denominator will be gamma or delta.
def construct_C_term(a_x, b_x, c_x, alpha, beta, denominator, tau):
    return multiply(G1, ((int(a_x(tau)) * beta) + (int(b_x(tau)) * alpha) + int(c_x(tau))) * pow(denominator, -1, q) % q)

# ---- tests for the two setup helpers ----
# The tests use small, fixed values. They do not use the secret values above.
class TestSetupHelpers(unittest.TestCase):

    def test_generate_powers_of_tau_ZD_over_delta(self):
        # test_tau must not be a root of ZD; otherwise ZD(τ) = 0 and all
        # the points become the identity. Then the test proves nothing.
        test_tau, test_delta, degree = 8, 7, 2
        points = generate_powers_of_tau_ZD_over_delta(test_tau, test_delta, degree)

        self.assertEqual(len(points), degree + 1)
        self.assertFalse(eq(points[0], Z1))

        # the list goes from the highest power to the lowest power:
        # [τ²·ZD(τ)/δ]G1, [τ¹·ZD(τ)/δ]G1, [τ⁰·ZD(τ)/δ]G1
        for j, i in enumerate(range(degree, -1, -1)):
            expected_scalar = GF(test_tau)**i * ZD(GF(test_tau)) / GF(test_delta)
            self.assertTrue(eq(points[j], multiply(G1, int(expected_scalar))))

    def test_construct_C_term(self):
        a_x = galois.Poly([1, 2], field=GF)    # a(x) = x + 2
        b_x = galois.Poly([3, 4], field=GF)    # b(x) = 3x + 4
        c_x = galois.Poly([5, 6], field=GF)    # c(x) = 5x + 6
        test_alpha, test_beta, test_denominator, test_tau = 11, 13, 7, 8

        point = construct_C_term(a_x, b_x, c_x, test_alpha, test_beta, test_denominator, test_tau)

        # (β·a(τ) + α·b(τ) + c(τ)) / denominator
        t = GF(test_tau)
        expected_scalar = (GF(test_beta) * a_x(t) + GF(test_alpha) * b_x(t) + c_x(t)) / GF(test_denominator)
        self.assertTrue(eq(point, multiply(G1, int(expected_scalar))))


unittest.TextTestRunner(verbosity=2).run(
    unittest.TestLoader().loadTestsFromTestCase(TestSetupHelpers))


ell = 2
As = poly_vec_to_ec_vec(qap.A_polys, G1, tau)
Bs = poly_vec_to_ec_vec(qap.B_polys, G2, tau)
Bs1 = poly_vec_to_ec_vec(qap.B_polys, G1, tau)
Cs_gamma = [construct_C_term(qap.A_polys[i], qap.B_polys[i], qap.C_polys[i], alpha, beta, gamma, tau) for i in range(0, ell)]
Cs_delta = [construct_C_term(qap.A_polys[i], qap.B_polys[i], qap.C_polys[i], alpha, beta, delta, tau) for i in range(ell, len(w))]
Qs = generate_powers_of_tau_ZD_over_delta(tau, delta, 4) # 4 = |D|-2
Alpha = multiply(G1, alpha)
Beta = multiply(G2, beta)
Beta1 = multiply(G1, beta)
Delta = multiply(G2, delta)
Delta1 = multiply(G1, delta)
Gamma = multiply(G2, gamma)


# ---- Prover ----
def inner_product_scalar_polys(w, polys):
    acc = galois.Poly([0], field=GF)
    for i in range(len(polys)):
        acc = acc + w[i] * polys[i]
    return acc

def inner_product_ec(w, ecs, identity=Z1):
    acc = identity
    for i in range(len(ecs)):
        acc = add(acc, multiply(ecs[i], int(w[i])))
    return acc

def eval_powers_of_tau(ptau, coeffs):
    difference = len(ptau) - len(coeffs)
    acc = Z1
    for i in range(len(coeffs)):
        acc = add(acc, multiply(ptau[i+difference], int(coeffs[i])))
    return acc

a_of_x = inner_product_scalar_polys(w, qap.A_polys)
b_of_x = inner_product_scalar_polys(w, qap.B_polys)
c_of_x = inner_product_scalar_polys(w, qap.C_polys)

h, rem = divmod(a_of_x*b_of_x - c_of_x, ZD)

# sanity check, not a proof
assert rem == 0

# evaluate on powers of tau (Qs)
H = eval_powers_of_tau(Qs, h.coeffs)

# add multiple points together e.g. add_many(C, H, P), add_many(G1, G1, G1, G1)
def add_many(*args):
    acc = Z1
    for arg in args:
        acc = add(acc, arg)
    return acc

# add multiple for G2 points
def add_many2(*args):
    acc = Z2
    for arg in args:
        acc = add(acc, arg)
    return acc

r = secrets.randbelow(q)
s = secrets.randbelow(q)

A = add_many(Alpha, inner_product_ec(w, As), multiply(Delta1, r))
B = add_many2(Beta, inner_product_ec(w, Bs, identity=Z2), multiply(Delta, s))
B1= add_many(Beta1, inner_product_ec(w, Bs1), multiply(Delta1, s))
C = add_many(H, inner_product_ec(w[ell:],Cs_delta), multiply(A,s), multiply(B1,r), multiply(Delta1, (pow(-1,-1,q)*r*s)%q))
public_witness = w[:ell]

# ---- tests for the proof points ----
# These tests use the secret values from the setup. Only the test can do this.
# The prover must get the same points, but it uses the elliptic curve points
# only, because it does not know τ, α, β or δ.
class TestProof(unittest.TestCase):

    def setUp(self):
        self.t = GF(tau)

    def test_A(self):
        # A = [a(τ) + α + rδ]G1
        expected_scalar = a_of_x(self.t) + GF(alpha) + GF((r*delta)%q)
        self.assertFalse(eq(A, Z1))
        self.assertTrue(eq(A, multiply(G1, int(expected_scalar))))

    def test_B(self):
        # B = [b(τ) + β + sδ]G2 
        expected_scalar = b_of_x(self.t) + GF(beta) + GF((s*delta)%q)
        self.assertFalse(eq(B, Z2))
        self.assertTrue(eq(B, multiply(G2, int(expected_scalar))))

    def test_C(self):
        a_scalar = a_of_x(self.t) + GF(alpha) + GF((r * delta) % q)
        b1_scalar = b_of_x(self.t) + GF(beta) + GF((s*delta)%q)

        # C = [(Σ wᵢ(β·aᵢ(τ) + α·bᵢ(τ) + cᵢ(τ)) + h(τ)·ZD(τ)) / δ]G1 + sA + rB1 - rsδG1
        # The sum uses the private part of the witness only (i ≥ ell).
        private_sum = GF(0)
        for i in range(ell, len(w)):
            private_sum = private_sum + w[i] * (GF(beta) * qap.A_polys[i](self.t)
                                                + GF(alpha) * qap.B_polys[i](self.t)
                                                + qap.C_polys[i](self.t))
        expected_scalar = ((private_sum + h(self.t) * ZD(self.t)) / GF(delta)) + (GF(s)*a_scalar) + (GF(r)*b1_scalar) - GF((s*r*delta)%q) 
        self.assertFalse(eq(C, Z1))
        self.assertTrue(eq(C, multiply(G1, int(expected_scalar))))


unittest.TextTestRunner(verbosity=2).run(
    unittest.TestLoader().loadTestsFromTestCase(TestProof))


# ---- Verifier ----
X = inner_product_ec(public_witness, Cs_gamma)

lhs = pairing(B, A)
rhs = pairing(Delta, C) * pairing(Gamma, X) * pairing(Beta, Alpha)

if lhs == rhs:
    print("verification success")
else:
    print("verification failed")
    
# ---- test for the public input point ----
# This test uses the secret values from the setup. The verifier cannot do this.
class TestVerifier(unittest.TestCase):

    def test_X(self):
        # X = [(Σ wᵢ(β·aᵢ(τ) + α·bᵢ(τ) + cᵢ(τ))) / γ]G1
        # The sum uses the public part of the witness only (i < ell).
        t = GF(tau)
        # the sum uses w, not public_witness, so that a bad slice is detected
        self.assertTrue((public_witness == w[:ell]).all())
        public_sum = GF(0)
        for i in range(0, ell):
            public_sum = public_sum + w[i] * (GF(beta) * qap.A_polys[i](t)
                                             + GF(alpha) * qap.B_polys[i](t)
                                             + qap.C_polys[i](t))
        expected_scalar = public_sum / GF(gamma)
        self.assertFalse(eq(X, Z1))
        self.assertTrue(eq(X, multiply(G1, int(expected_scalar))))


unittest.TextTestRunner(verbosity=2).run(
    unittest.TestLoader().loadTestsFromTestCase(TestVerifier))

