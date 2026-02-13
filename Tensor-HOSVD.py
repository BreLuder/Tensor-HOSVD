#---------Unfoldings-------------------

#Unfolding function, given a tensor and a fixed mode i
#computes the i-unfolding of the tensor.
#All_unfoldings, given a tensor computes the number 
#of its dimensions and computes all the i-unfoldings.
#It returns a list of unfoldings.

def unfolding(tensor, mode):
        return np.reshape(np.moveaxis(tensor, mode, 0), (tensor.shape[mode], -1))

def all_unfoldings(tensor):
    unfolded_tens = []
    for mode in range(tensor.ndim):
        unfolded_tens.append(unfolding(tensor, mode))
    return unfolded_tens

#--------Mode-i products------------

#mode_i_product, given a tensor, a matrix and the specific mode i,
#computes the mode_i product between tensor and matrix.
#all_modes function, given a tensor and matrix, returns the results,
#of the application of all mode_i products applied sequentially.

def mode_i_product(tensor, matrix, mode):
        res = np.tensordot(matrix, tensor, axes=[1, mode])
        return np.moveaxis(res, 0, mode)

def all_modes(tensor, matrices):
        final_tensor = tensor
        for mode in range(tensor.ndim):
          final_tensor = mode_i_product(final_tensor, matrices[mode], mode)
        return final_tensor


#-----------SVD functions---------------
#complete_factor_matrix computs the SVD of the matrix and returns,
#the matrix containing the left singular eigenvectors.
#svd_factorization computes the left singular eigenvectors of all matrices
#belonging to a list. It returns the list of the U matrices.

def complete_factor_matrix(matrix):
        U, s, Vh = svd(matrix, full_matrices=False)
        return U

def svd_factorization(unfolded_tens):
    num_modes = len(unfolded_tens)
    factors = []
    
    for i in range(num_modes):
        U_i = complete_factor_matrix(unfolded_tens[i])
        factors.append(U_i)
        
    return factors

#-----------Columns extraction-------
#These two function are specifically designed to
#compute the truncated svd based on the rank of the
#matrices.


def c_extraction(matrix):
        rank = np.linalg.matrix_rank(matrix)
        return matrix[:, :rank]

def columns_extraction(factors):
  extracted_factors = []
  for i in range(len(factors)):
    extracted_factors.append(c_extraction(factors[i]))
  return extracted_factors



#HOSVD computation


def classic_HOSVD (tensor):

  unfolded_A = all_unfoldings(tensor)

  left_matrices = svd_factorization(unfolded_A)

  U_matrices = columns_extraction(left_matrices)
  U_transposed = [m.T for m in U_matrices]

  classic_S_r = all_modes(tensor, U_transposed)
  classic_A_r = all_modes(classic_S_r, U_matrices)
  return classic_S_r, classic_A_r

def alternative_HOSVD(tensor):
    unfolded_A = all_unfoldings(tensor)

    left_matrices = svd_factorization(unfolded_A)

    U_matrices = columns_extraction(left_matrices)
    U_transposed = [m.T for m in U_matrices]

    final_tensor = tensor
    for mode in range(tensor.ndim-1):
        final_tensor = mode_i_product(final_tensor, U_transposed[mode], mode)

    alternative_S_r = mode_i_product(final_tensor, U_transposed[tensor.ndim-1], tensor.ndim-1)
    alternative_A_r = all_modes(alternative_S_r, U_matrices)
    return alternative_S_r, alternative_A_r