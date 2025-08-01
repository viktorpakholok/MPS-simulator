import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from typing import List, Tuple
import warnings

warnings.filterwarnings('ignore')


class MPS:

    def __init__(self, tensors: List[np.ndarray]):
        self.tensors = tensors
        self.n_sites = len(tensors)
        self.validate()

    def validate(self):
        for i in range(self.n_sites - 1):
            if self.tensors[i].shape[2] != self.tensors[i+1].shape[0]:
                raise ValueError(f"Bond dimension mismatch at sites {i}-{i+1}")

    @classmethod
    def random(cls, n_sites: int, d: int, chi_max: int = 10):
        tensors = []

        for i in range(n_sites):
            if i == 0:  # Left boundary
                chi_left = 1
                chi_right = min(chi_max, d**(min(i+1, n_sites-i-1)))
            elif i == n_sites - 1:  # Right boundary
                chi_left = min(chi_max, d**(min(i, n_sites-i)))
                chi_right = 1
            else:  # Bulk
                chi_left = min(chi_max, d**(min(i, n_sites-i)))
                chi_right = min(chi_max, d**(min(i+1, n_sites-i-1)))

            tensor = np.random.randn(chi_left, d, chi_right)
            tensors.append(tensor)

        return cls(tensors)

    @classmethod
    def product_state(cls, states: List[int], d: int = 2):
        n_sites = len(states)
        tensors = []

        for i, state in enumerate(states):
            if i == 0:
                tensor = np.zeros((1, d, 1))
            elif i == n_sites - 1:
                tensor = np.zeros((1, d, 1))
            else:
                tensor = np.zeros((1, d, 1))

            tensor[0, state, 0] = 1.0
            tensors.append(tensor)

        return cls(tensors)

    def copy(self):
        return MPS([tensor.copy() for tensor in self.tensors])

    def bond_dimensions(self) -> List[int]:
        dims = [1]  # Left boundary
        for i in range(self.n_sites - 1):
            dims.append(self.tensors[i].shape[2])
        dims.append(1)  # Right boundary
        return dims

    def max_bond_dim(self) -> int:
        return max(self.bond_dimensions())


def svd_truncate(matrix: np.ndarray, chi_max: int, tol: float = 1e-12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    U, S, Vt = np.linalg.svd(matrix, full_matrices=False)

    # Truncate based on tolerance
    mask = S > tol
    S = S[mask]
    U = U[:, mask]
    Vt = Vt[mask, :]

    # Truncate based on bond dimension
    if len(S) > chi_max:
        S = S[:chi_max]
        U = U[:, :chi_max]
        Vt = Vt[:chi_max, :]

    return U, S, Vt


def apply_two_site_gate(tensor_left: np.ndarray, tensor_right: np.ndarray,
                       gate: np.ndarray, chi_max: int) -> Tuple[np.ndarray, np.ndarray]:
    chi_left, d, chi_mid = tensor_left.shape
    chi_mid2, d2, chi_right = tensor_right.shape

    assert chi_mid == chi_mid2 and d == d2

    # Contract tensors and reshape for gate application
    theta = np.tensordot(tensor_left, tensor_right, axes=([2], [0]))

    # Apply gate: gate[d,d,d,d] * theta[chi_left,d,d,chi_right] -> new_theta
    new_theta = np.tensordot(gate, theta, axes=([0, 1], [1, 2]))
    new_theta = new_theta.transpose([2, 0, 1, 3])

    # Reshape for SVD
    theta_matrix = new_theta.reshape(chi_left * d, d * chi_right)

    # Perform SVD with truncation
    U, S, Vt = svd_truncate(theta_matrix, chi_max)

    # Reshape back to MPS tensors
    chi_new = len(S)
    new_left = U.reshape(chi_left, d, chi_new)
    new_right = (np.diag(S) @ Vt).reshape(chi_new, d, chi_right)

    return new_left, new_right


def pauli_matrices():
    I = np.array([[1, 0], [0, 1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return I, X, Y, Z


def heisenberg_gate(J: float, dt: float) -> np.ndarray:
    I, X, Y, Z = pauli_matrices()

    H = J * (np.kron(X, X) + np.kron(Y, Y) + np.kron(Z, Z))

    U = expm(-1j * dt * H)

    return U.reshape(2, 2, 2, 2)


def ising_gate(J: float, h: float, dt: float) -> np.ndarray:

    I, X, Y, Z = pauli_matrices()

    H = -J * np.kron(Z, Z) - h/2 * (np.kron(X, I) + np.kron(I, X))

    U = expm(-1j * dt * H)

    return U.reshape(2, 2, 2, 2)


class TEBD:

    def __init__(self, mps: MPS, hamiltonian_params: dict, chi_max: int = 50):
        self.mps = mps.copy()
        self.chi_max = chi_max
        self.ham_params = hamiltonian_params
        self.time = 0.0

        # Initialize gates based on Hamiltonian type
        self._init_gates()

    def _init_gates(self):
        model = self.ham_params.get('model', 'heisenberg')

        if model == 'heisenberg':
            J = self.ham_params.get('J', 1.0)
            self.gate_func = lambda dt: heisenberg_gate(J, dt)
        elif model == 'ising':
            J = self.ham_params.get('J', 1.0)
            h = self.ham_params.get('h', 0.5)
            self.gate_func = lambda dt: ising_gate(J, h, dt)
        else:
            raise ValueError(f"Unknown model: {model}")

    def evolve_step(self, dt: float, order: int = 2):
        if order == 1:
            self._evolve_first_order(dt)
        elif order == 2:
            self._evolve_second_order(dt)
        else:
            raise ValueError("Only orders 1 and 2 are supported")

        self.time += dt

    def _evolve_first_order(self, dt: float):
        gate = self.gate_func(dt)

        # Apply gates to all even bonds
        for i in range(0, self.mps.n_sites - 1, 2):
            self._apply_gate(i, gate)

        # Apply gates to all odd bonds
        for i in range(1, self.mps.n_sites - 1, 2):
            self._apply_gate(i, gate)

    def _evolve_second_order(self, dt: float):
        gate_half = self.gate_func(dt/2)
        gate_full = self.gate_func(dt)

        # Forward sweep with half time step
        for i in range(0, self.mps.n_sites - 1, 2):
            self._apply_gate(i, gate_half)

        # Full time step on odd bonds
        for i in range(1, self.mps.n_sites - 1, 2):
            self._apply_gate(i, gate_full)

        # Backward sweep with half time step
        for i in range(0, self.mps.n_sites - 1, 2):
            self._apply_gate(i, gate_half)

    def _apply_gate(self, site: int, gate: np.ndarray):
        if site >= self.mps.n_sites - 1:
            return

        left_tensor = self.mps.tensors[site]
        right_tensor = self.mps.tensors[site + 1]

        new_left, new_right = apply_two_site_gate(
            left_tensor, right_tensor, gate, self.chi_max
        )

        self.mps.tensors[site] = new_left
        self.mps.tensors[site + 1] = new_right

    def evolve(self, total_time: float, dt: float, order: int = 2) -> dict:
        n_steps = int(total_time / dt)
        times = []
        bond_dims = []

        print("Starting TEBD evolution:")
        print(f"Total time: {total_time}, dt: {dt}, steps: {n_steps}")
        print(f"Initial max bond dim: {self.mps.max_bond_dim()}")

        for step in range(n_steps):
            self.evolve_step(dt, order)

            if step % max(1, n_steps // 10) == 0:
                times.append(self.time)
                bond_dims.append(self.mps.max_bond_dim())
                print(f"Step {step}/{n_steps}, t={self.time:.3f}, "
                      f"max χ={self.mps.max_bond_dim()}")

        return {
            'times': times,
            'bond_dimensions': bond_dims,
            'final_time': self.time,
            'final_mps': self.mps.copy()
        }


def local_magnetization(mps: MPS, site: int, direction: str = 'z') -> float:
    I, X, Y, Z = pauli_matrices()

    if direction.lower() == 'x':
        op = X
    elif direction.lower() == 'y':
        op = Y
    elif direction.lower() == 'z':
        op = Z
    else:
        raise ValueError("Direction must be 'x', 'y', or 'z'")

    tensor = mps.tensors[site]
    chi_left, d, chi_right = tensor.shape

    op_tensor = np.zeros_like(tensor, dtype=complex)
    for a in range(chi_left):
        for c in range(chi_right):
            op_tensor[a, :, c] = op @ tensor[a, :, c]

    return np.real(np.sum(np.conj(tensor) * op_tensor))


def total_magnetization(mps: MPS, direction: str = 'z') -> float:
    return sum(local_magnetization(mps, i, direction) for i in range(mps.n_sites))


def demo_heisenberg_evolution():
    print("=" * 60)
    print("HEISENBERG MODEL EVOLUTION DEMO")
    print("=" * 60)

    n_sites = 10
    chi_max = 30

    initial_state = [i % 2 for i in range(n_sites)]  # Alternating spins
    mps = MPS.product_state(initial_state)

    print(f"Initial state: {initial_state}")
    print(f"Initial bond dimensions: {mps.bond_dimensions()}")

    ham_params = {'model': 'heisenberg', 'J': 1.0}
    tebd = TEBD(mps, ham_params, chi_max)

    total_time = 2.0
    dt = 0.1

    results = tebd.evolve(total_time, dt, order=2)

    print(f"\nFinal time: {results['final_time']:.3f}")
    print(f"Final max bond dim: {results['final_mps'].max_bond_dim()}")

    # Plot bond dimension growth
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.plot(results['times'], results['bond_dimensions'], 'b.-')
    plt.xlabel('Time')
    plt.ylabel('Max Bond Dimension')
    plt.title('Bond Dimension Growth')
    plt.grid(True)

    times = np.linspace(0, total_time, 21)
    magnetizations = []

    tebd_mag = TEBD(MPS.product_state(initial_state), ham_params, chi_max)

    for t in times:
        if t > 0:
            tebd_mag.evolve_step(times[1] - times[0])
        mag = total_magnetization(tebd_mag.mps, 'z')
        magnetizations.append(mag)

    plt.subplot(1, 2, 2)
    plt.plot(times, magnetizations, 'r.-')
    plt.xlabel('Time')
    plt.ylabel('Total Magnetization ⟨Sz⟩')
    plt.title('Magnetization Evolution')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    return results


def demo_ising_evolution():
    print("=" * 60)
    print("TRANSVERSE ISING MODEL EVOLUTION DEMO")
    print("=" * 60)

    n_sites = 8
    chi_max = 40

    mps = MPS.product_state([0] * n_sites)

    print("Initial state: all spins down")
    print(f"Initial bond dimensions: {mps.bond_dimensions()}")

    ham_params = {'model': 'ising', 'J': 1.0, 'h': 0.5}
    tebd = TEBD(mps, ham_params, chi_max)

    total_time = 3.0
    dt = 0.05

    results = tebd.evolve(total_time, dt, order=2)

    print(f"\nFinal time: {results['final_time']:.3f}")
    print(f"Final max bond dim: {results['final_mps'].max_bond_dim()}")

    return results


if __name__ == "__main__":
    print("TEBD Algorithm for 1D MPS Systems")
    print("==================================")

    print("\n1. Running Heisenberg model demo...")
    heisenberg_results = demo_heisenberg_evolution()

    print("\n2. Running Ising model demo...")
    ising_results = demo_ising_evolution()

    print("\nTEBD demonstrations completed!")
    print(f"Heisenberg final χ_max: {heisenberg_results['final_mps'].max_bond_dim()}")
    print(f"Ising final χ_max: {ising_results['final_mps'].max_bond_dim()}")
