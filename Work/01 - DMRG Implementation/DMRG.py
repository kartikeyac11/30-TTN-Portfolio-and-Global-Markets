"""
Density Matrix Renormalization Group (DMRG) Implementation

This module implements the DMRG algorithm for finding ground states
of 1D quantum many-body systems using Matrix Product States (MPS).
"""

import numpy as np
from scipy.linalg import svd
from scipy.sparse.linalg import eigsh, LinearOperator
from typing import List, Tuple, Optional
import warnings


class MPS:
    """Matrix Product State representation."""
    
    def __init__(self, L: int, d: int, D: int):
        """
        Initialize an MPS in right-canonical form.
        
        Parameters:
        -----------
        L : int
            System length (number of sites)
        d : int
            Physical dimension (e.g., 2 for spin-1/2)
        D : int
            Bond dimension (maximum Schmidt rank)
        """
        self.L = L
        self.d = d
        self.D = D
        self.tensors = []
        
        # Compute bond dimensions ensuring consistency
        # chi[i] = bond dimension between site i-1 and site i
        chi = [1]  # Left boundary
        for i in range(1, L):
            # Bond dimension grows from left
            chi_left = min(D, d ** i)
            # Bond dimension grows from right
            chi_right = min(D, d ** (L - i))
            # Take minimum to ensure valid MPS
            chi.append(min(chi_left, chi_right))
        chi.append(1)  # Right boundary
        
        # Initialize with random tensors
        for i in range(L):
            chi_l = chi[i]
            chi_r = chi[i + 1]
            
            # Random initialization
            A = np.random.randn(chi_l, d, chi_r) + 0.0j
            A /= np.linalg.norm(A)
            self.tensors.append(A)
        
        # Right-canonicalize
        self.right_canonicalize()
    
    def right_canonicalize(self):
        """Right-canonicalize the entire MPS."""
        for i in range(self.L - 1, 0, -1):
            self._move_center_left(i)
    
    def left_canonicalize(self):
        """Left-canonicalize the entire MPS."""
        for i in range(self.L - 1):
            self._move_center_right(i)
    
    def _move_center_right(self, site: int):
        """Move orthogonality center from site to site+1."""
        A = self.tensors[site]
        chi_l, d, chi_r = A.shape
        
        # Reshape and SVD
        A_mat = A.reshape(chi_l * d, chi_r)
        U, s, Vh = svd(A_mat, full_matrices=False)
        
        # Truncate
        m = min(len(s), self.D)
        U = U[:, :m]
        s = s[:m]
        Vh = Vh[:m, :]
        
        # Normalize singular values
        s = s / np.linalg.norm(s)
        
        # Update tensors
        self.tensors[site] = U.reshape(chi_l, d, m)
        if site < self.L - 1:
            self.tensors[site + 1] = np.tensordot(np.diag(s) @ Vh, 
                                                   self.tensors[site + 1], axes=([1], [0]))
    
    def _move_center_left(self, site: int):
        """Move orthogonality center from site to site-1."""
        A = self.tensors[site]
        chi_l, d, chi_r = A.shape
        
        # Reshape and SVD
        A_mat = A.reshape(chi_l, d * chi_r)
        U, s, Vh = svd(A_mat, full_matrices=False)
        
        # Truncate
        m = min(len(s), self.D)
        U = U[:, :m]
        s = s[:m]
        Vh = Vh[:m, :]
        
        # Normalize singular values
        s = s / np.linalg.norm(s)
        
        # Update tensors
        self.tensors[site] = Vh.reshape(m, d, chi_r)
        if site > 0:
            self.tensors[site - 1] = np.tensordot(self.tensors[site - 1], 
                                                   U @ np.diag(s), axes=([2], [0]))


def build_mpo_heisenberg(L: int, J: float = 1.0, h: float = 0.0) -> List[np.ndarray]:
    """
    Build MPO for Heisenberg XXX model.
    
    H = J * sum_i (Sx_i Sx_{i+1} + Sy_i Sy_{i+1} + Sz_i Sz_{i+1}) - h * sum_i Sz_i
    
    MPO structure (bond dimension 5):
    W = | I    0    0    0    0  |
        | Sp   0    0    0    0  |
        | Sm   0    0    0    0  |
        | Sz   0    0    0    0  |
        | -hSz J/2*Sm J/2*Sp J*Sz I |
    
    where Sp = Sx + i*Sy, Sm = Sx - i*Sy
    """
    d = 2
    
    # Spin operators
    Sp = np.array([[0, 1], [0, 0]], dtype=complex)  # S+
    Sm = np.array([[0, 0], [1, 0]], dtype=complex)  # S-
    Sz = np.array([[0.5, 0], [0, -0.5]], dtype=complex)
    I = np.eye(2, dtype=complex)
    Z = np.zeros((2, 2), dtype=complex)
    
    # MPO bond dimension
    w = 5
    
    tensors = []
    for i in range(L):
        if i == 0:
            # Left boundary: (1, d, d, w)
            W = np.zeros((1, d, d, w), dtype=complex)
            W[0, :, :, 0] = I
            W[0, :, :, 1] = Sp
            W[0, :, :, 2] = Sm
            W[0, :, :, 3] = Sz
            W[0, :, :, 4] = -h * Sz
        elif i == L - 1:
            # Right boundary: (w, d, d, 1)
            W = np.zeros((w, d, d, 1), dtype=complex)
            W[0, :, :, 0] = -h * Sz
            W[1, :, :, 0] = (J / 2) * Sm
            W[2, :, :, 0] = (J / 2) * Sp
            W[3, :, :, 0] = J * Sz
            W[4, :, :, 0] = I
        else:
            # Bulk: (w, d, d, w)
            W = np.zeros((w, d, d, w), dtype=complex)
            # Row 0: identity passes through
            W[0, :, :, 0] = I
            W[0, :, :, 1] = Sp
            W[0, :, :, 2] = Sm
            W[0, :, :, 3] = Sz
            W[0, :, :, 4] = -h * Sz
            # Rows 1-3: operators waiting to be contracted
            W[1, :, :, 4] = (J / 2) * Sm
            W[2, :, :, 4] = (J / 2) * Sp
            W[3, :, :, 4] = J * Sz
            # Row 4: identity passes through
            W[4, :, :, 4] = I
        
        tensors.append(W)
    
    return tensors


class DMRG:
    """Density Matrix Renormalization Group algorithm."""
    
    def __init__(self, mps: MPS, mpo: List[np.ndarray], 
                 tol: float = 1e-8, max_sweeps: int = 20):
        """
        Initialize DMRG.
        
        Parameters:
        -----------
        mps : MPS
            Initial MPS state
        mpo : List[np.ndarray]
            Hamiltonian in MPO form
        tol : float
            Convergence tolerance
        max_sweeps : int
            Maximum number of sweeps
        """
        self.mps = mps
        self.mpo = mpo
        self.L = mps.L
        self.d = mps.d
        self.tol = tol
        self.max_sweeps = max_sweeps
        self.energy_history = []
        
        # Initialize environments
        self.left_envs = [None] * (self.L + 1)
        self.right_envs = [None] * (self.L + 1)
        
        # Boundary conditions
        self.left_envs[0] = np.ones((1, 1, 1), dtype=complex)
        self.right_envs[self.L] = np.ones((1, 1, 1), dtype=complex)
        
        # Build right environments
        self._build_right_envs()
    
    def _build_right_envs(self):
        """Build all right environments from right to left."""
        for i in range(self.L - 1, -1, -1):
            self.right_envs[i] = self._contract_right(i)
    
    def _build_left_envs(self):
        """Build all left environments from left to right."""
        for i in range(self.L):
            self.left_envs[i + 1] = self._contract_left(i)
    
    def _contract_right(self, site: int) -> np.ndarray:
        """
        Contract site into right environment.
        
        R has shape (ket_right, w_right, bra_right)
        Result: (ket_left, w_left, bra_left)
        
        Indices:
        - a=ket_l, s=d_ket, b=ket_r
        - w=w_r, c=bra_r
        - v=w_l, t=d_bra
        - d=bra_l
        """
        A = self.mps.tensors[site]  # (a, s, b) = (ket_l, d_ket, ket_r)
        W = self.mpo[site]  # (v, t, s, w) = (w_l, d_bra, d_ket, w_r)
        R = self.right_envs[site + 1]  # (b, w, c) = (ket_r, w_r, bra_r)
        A_conj = A.conj()  # (d, t, c) = (bra_l, d_bra, bra_r)
        
        # Contract: b, s, w, t, c
        # Result: (a, v, d) = (ket_l, w_l, bra_l)
        result = np.einsum('asb,bwc,vtsw,dtc->avd', A, R, W, A_conj)
        
        return result
    
    def _contract_left(self, site: int) -> np.ndarray:
        """
        Contract site into left environment.
        
        L has shape (bra_left, w_left, ket_left)
        Result: (bra_right, w_right, ket_right)
        
        Indices:
        - d=bra_l, v=w_l, a=ket_l
        - t=d_bra, c=bra_r
        - s=d_ket, w=w_r
        - b=ket_r
        """
        A = self.mps.tensors[site]  # (a, s, b) = (ket_l, d_ket, ket_r)
        W = self.mpo[site]  # (v, t, s, w) = (w_l, d_bra, d_ket, w_r)
        L = self.left_envs[site]  # (d, v, a) = (bra_l, w_l, ket_l)
        A_conj = A.conj()  # (d, t, c) = (bra_l, d_bra, bra_r)
        
        # Contract: d, v, a, t, s
        # Result: (c, w, b) = (bra_r, w_r, ket_r)
        result = np.einsum('dva,dtc,vtsw,asb->cwb', L, A_conj, W, A)
        
        return result
    
    def _apply_H_eff(self, x: np.ndarray, site: int) -> np.ndarray:
        """
        Apply effective Hamiltonian to a vector.
        
        H_eff |psi> = L W R |psi>
        
        Indices:
        - d=bra_l, v=w_l, a=ket_l
        - s=d_ket, b=ket_r
        - t=d_bra, w=w_r
        - c=bra_r
        
        L: (d, v, a) = (bra_l, w_l, ket_l)
        psi: (a, s, b) = (ket_l, d_ket, ket_r)
        W: (v, t, s, w) = (w_l, d_bra, d_ket, w_r)
        R: (b, w, c) = (ket_r, w_r, bra_r)
        Result: (d, t, c) = (bra_l, d_bra, bra_r)
        """
        A = self.mps.tensors[site]
        chi_l, d_phys, chi_r = A.shape
        
        # Reshape x to tensor form
        psi = x.reshape(chi_l, d_phys, chi_r)
        
        L = self.left_envs[site]  # (d, v, a)
        W = self.mpo[site]  # (v, t, s, w)
        R = self.right_envs[site + 1]  # (b, w, c)
        
        # Contract: a, v, s, b, w
        # Result: (d, t, c)
        result = np.einsum('dva,asb,vtsw,bwc->dtc', L, psi, W, R)
        
        return result.flatten()
    
    def _optimize_site(self, site: int) -> float:
        """Optimize a single site and return energy."""
        A = self.mps.tensors[site]
        chi_l, d, chi_r = A.shape
        dim = chi_l * d * chi_r
        
        # Define linear operator
        def matvec(x):
            return self._apply_H_eff(x, site)
        
        H_op = LinearOperator((dim, dim), matvec=matvec, dtype=complex)
        
        # Initial guess
        v0 = A.flatten()
        
        try:
            if dim <= 20:
                # Small system: build full matrix and use dense solver
                H_dense = np.zeros((dim, dim), dtype=complex)
                for i in range(dim):
                    e_i = np.zeros(dim, dtype=complex)
                    e_i[i] = 1.0
                    H_dense[:, i] = matvec(e_i)
                H_dense = (H_dense + H_dense.conj().T) / 2
                eigenvals, eigenvecs = np.linalg.eigh(H_dense)
                energy = eigenvals[0]
                gs = eigenvecs[:, 0]
            else:
                # Large system: use sparse solver
                eigenvals, eigenvecs = eigsh(H_op, k=1, which='SA', v0=v0, maxiter=1000)
                energy = eigenvals[0]
                gs = eigenvecs[:, 0]
            
            # Update MPS tensor
            self.mps.tensors[site] = gs.reshape(chi_l, d, chi_r)
            
            return energy.real
            
        except Exception as e:
            warnings.warn(f"Eigensolver failed at site {site}: {e}")
            return np.inf
    
    def _sweep_right(self) -> float:
        """Sweep from left to right, return final energy."""
        energy = 0.0
        for site in range(self.L - 1):
            energy = self._optimize_site(site)
            # Move center right and update left environment
            self.mps._move_center_right(site)
            self.left_envs[site + 1] = self._contract_left(site)
        # Optimize last site
        energy = self._optimize_site(self.L - 1)
        return energy
    
    def _sweep_left(self) -> float:
        """Sweep from right to left, return final energy."""
        energy = 0.0
        for site in range(self.L - 1, 0, -1):
            energy = self._optimize_site(site)
            # Move center left and update right environment
            self.mps._move_center_left(site)
            self.right_envs[site] = self._contract_right(site)
        # Optimize first site
        energy = self._optimize_site(0)
        return energy
    
    def run(self) -> Tuple[float, MPS]:
        """
        Run DMRG algorithm.
        
        Returns:
        --------
        Tuple[float, MPS]
            Final energy and optimized MPS
        """
        print("Starting DMRG optimization...")
        print(f"System size: L={self.L}, bond dimension: D={self.mps.D}")
        
        for sweep in range(self.max_sweeps):
            # Right sweep
            energy_r = self._sweep_right()
            # Left sweep
            energy_l = self._sweep_left()
            
            energy = (energy_r + energy_l) / 2
            self.energy_history.append(energy)
            
            print(f"Sweep {sweep + 1:3d}: E = {energy:.12f}")
            
            # Check convergence
            if sweep > 0:
                dE = abs(self.energy_history[-1] - self.energy_history[-2])
                if dE < self.tol:
                    print(f"Converged after {sweep + 1} sweeps! dE = {dE:.2e}")
                    break
        
        final_energy = self.energy_history[-1]
        print(f"\nFinal energy: {final_energy:.12f}")
        
        return final_energy, self.mps


def compute_energy(mps: MPS, mpo: List[np.ndarray]) -> float:
    """Compute expectation value <psi|H|psi>."""
    L = mps.L
    
    # Start with left boundary
    env = np.ones((1, 1, 1), dtype=complex)
    
    for i in range(L):
        A = mps.tensors[i]
        W = mpo[i]
        
        # Contract A* with env
        A_conj = A.conj()
        env_A = np.tensordot(env, A_conj, axes=([2], [0]))
        
        # Contract with W
        env_AW = np.tensordot(env_A, W, axes=([1, 2], [0, 2]))
        env_AW = env_AW.transpose(0, 3, 2, 1)
        
        # Contract with A
        env = np.tensordot(env_AW, A, axes=([0, 2], [0, 1]))
        env = env.transpose(1, 0, 2)
    
    return env[0, 0, 0].real


def example_usage():
    """Example: DMRG for Heisenberg spin chain."""
    # Parameters
    L = 10   # System length
    d = 2    # Spin-1/2
    D = 20   # Bond dimension
    J = 1.0  # Exchange coupling
    h = 0.0  # Magnetic field
    
    print("=" * 60)
    print("DMRG for 1D Heisenberg XXX Model")
    print("=" * 60)
    print(f"Parameters: L={L}, D={D}, J={J}, h={h}")
    print()
    
    # Build MPO
    mpo = build_mpo_heisenberg(L, J=J, h=h)
    
    # Initialize MPS
    mps = MPS(L, d, D)
    
    # Run DMRG
    dmrg = DMRG(mps, mpo, tol=1e-8, max_sweeps=30)
    energy, mps_final = dmrg.run()
    
    # Results
    print()
    print("=" * 60)
    print("Results")
    print("=" * 60)
    print(f"Ground state energy: {energy:.10f}")
    print(f"Energy per site:     {energy / L:.10f}")
    print(f"Energy per bond:     {energy / (L - 1):.10f}")
    print()
    
    # Reference: Bethe ansatz gives E/L ≈ -0.4431 for infinite chain
    # For finite chains, there are corrections
    print("Reference values:")
    print("  Infinite chain (Bethe ansatz): E/site ≈ 1/4 - ln(2) ≈ -0.4431")
    print("  Finite chain corrections apply for small L")
    
    return energy, mps_final


if __name__ == "__main__":
    example_usage()
