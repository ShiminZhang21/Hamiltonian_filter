In this folder we will: 
1. load the hamiltonian from FeSn_hr.dat
2. Diagonalize it and plot band structure
3. Identify the hopping terms related to the dz-dz orbital interlayer hopping, which need: 
    1. load information of each wannier orbital: 
        atom type, atom center, projected atomic orbital type 
    2. Build matrix element filter: 
        let t_ij=0 if: 
            "both atom type are Fe" AND "vector between two atoms have 99% projection on z direction"
            AND "both atom orbital projected to dz2"
    3. get the new matrix element and diagonalize and plot it again. 