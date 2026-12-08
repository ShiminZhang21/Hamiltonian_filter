# Hamiltonian loader for Wannier functions

class Hamiltonian:
    def __init__(self, hamiltonian_file=None):
        #==================================================
        #===== parameters initialization===================
        #==================================================
        #[TODO] Add any necessary initialization code for the hamiltonian
        self.hamiltonian = None


        #===== load the hamiltonian from file==============
        if hamiltonian_file is not None:
            self.load_hamiltonian(hamiltonian_file)

        self.hamiltonian_file = hamiltonian_file
    
    #loading hamiltonian from file
    def load_hamiltonian(self, hamiltonian_file):
        #load hamiltonian from file(current wannier90_hr.dat format)
        raise NotImplementedError("This method is not implemented yet.")
    
    def parse_hr_data(self, h5_file):
        #parse the raw information from wannier90_hr.dat file
        raise NotImplementedError("This method is not implemented yet.")