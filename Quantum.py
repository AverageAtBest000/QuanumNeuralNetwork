#!pip install qiskit
#!pip install qiskit-aer
from qiskit import QuantumCircuit, ClassicalRegister
from qiskit.circuit import ParameterVector
from qiskit.result import Counts
import numpy as np
from scipy.optimize import minimize
from qiskit_aer import AerSimulator

def main():
    train_str = ["a", "e", "j", "o","t","z"] # unseen_strings = ["e","z","g","k"] - make sure these are dif. so its actually learning
    print(f"Strings for training: {train_str}")

    train_in = [to_binary(s) for s in train_str] # unseen strings converted to binary
    print(f"Binary inputs: {train_in}")

    train_tar = [(''.join('1' if b =='0' else '0' for b in s)) for s in train_in] # targets are bitwise inverse of inputs - non trivial task

    qb_num = len(train_in[0])
    num_layers = 5 # using 6 or 7 increases capacity to learn but takes way too long
    num_pqc_params = qb_num * 2 * num_layers
    initial_weights = np.random.uniform(0, 2*np.pi, num_pqc_params) # np array w/ random weights b/w 0 and 2pi, length is num_pqc_params
    print(f"Initial weights: {initial_weights}")



    print("\nOptimixation starting")
    best = None
    for i in range(2): # AI's idea - Not sure how much this helps considering time it takes to run

        result = minimize(
            objective_function, # function to minimize
            initial_weights, # starting point
            args=(qb_num, num_layers, train_in, train_tar), # function's params.
            method='powell', # optimization method - should probably try other ones too
            options={'maxiter': 1000} # max num. of iterations
        )
        if best is None or result.fun < best.fun:
            best = result
    result = best

    print("\nFinished optimization")
    print(f"Final cost: {result.fun:.6f}")
    print(f"Converged?:{result.success}")

    print("\n Result on Unseen Data:")

    unseen_strings = ["e","z","g","k"]
    unseen_targets = [(''.join('1' if b=='0' else '0' for b in to_binary(s))) for s in unseen_strings]
    unseen_inputs = [to_binary(s) for s in unseen_strings]

    uns_num = len(unseen_inputs[0])

    unseen_outcomes = []
    simulator = AerSimulator()

    for bstr in unseen_inputs:
        encoded_qc = encode_bstr(bstr)
        pqc_qc, params = build_pqc(uns_num, result.x, num_layers=num_layers)

        expected_params = uns_num * 2 * num_layers

        param_bindings = {params[i]: result.x[i] for i in range(len(result.x))}
        pqc_bound = pqc_qc.assign_parameters(param_bindings)
        full_circuit = encoded_qc.compose(pqc_bound)
        full_circuit_measured = add_m(full_circuit)

        shots = 10000 # can increase
        job = simulator.run(full_circuit_measured, shots=shots)
        simulation_result = job.result()
        counts = simulation_result.get_counts(full_circuit_measured)
        unseen_outcomes.append(counts)

    average_cost_unseen = calculate_cost(unseen_outcomes, unseen_targets)

    print("\nDecoded outputs for unseen inputs:")
    i = 0
    for counts in unseen_outcomes:
        bit_length = len(unseen_targets[i])
        predicted_bits = majority_bstr(counts, bit_length)

        decoded = b2_to_str(predicted_bits)

        print(f"Input string: '{unseen_strings[i]}', Predicted binary: {predicted_bits}, Decoded: '{decoded}'")
        i+=1

    print(f"\nEvaluation Results on Unseen Data ({len(unseen_inputs)} states):")
    print(f"Average Cost on Unseen Data: {average_cost_unseen:.4f}")

    average_cost_train = result.fun

    print(f"\nPerformance Comparison:")
    print(f"Average Cost on Training Data ({len(train_in)} states): {average_cost_train:.4f}")
    print(f"Average Cost on Unseen Data ({len(unseen_inputs)} states): {average_cost_unseen:.4f}")

    bstr_out = majority_bstr(unseen_outcomes[0], len(unseen_targets[0]))

    print(f"\nMost likely binary output for '{unseen_strings[0]}' is: {bstr_out}")

    # if shorter than expected
    if len(bstr_out) < len(unseen_targets[0]):
        bstr_out = '0' * (len(unseen_targets[0]) - len(bstr_out)) + bstr_out

    decoded_text = b2_to_str(bstr_out)
    print(f"Decoded text from predicted binary: '{decoded_text}'")


#--------------------------------------------------------------------------------------------------------------------------------------------------------


def to_binary(input_string):
    b2_s=""
    for char in input_string:
        b2_s+=f"{ord(char)-ord('a'):05b}"
    return b2_s

def b2_to_str(b2_str):
    return ''.join(
        chr(ord('a') + max(0, min(25, int(b2_str[i:i+5], 2))))
        for i in range(0, len(b2_str), 5)
    )

def majority_bstr(counts, num_bits):
    bit_counts = [0] * num_bits
    total_counts = [0] * num_bits
    i = 0
    for bitstr, count in counts.items():
        bitstring = bitstr.zfill(num_bits)
        for bit in reversed(bitstring): #weird stuff w/ measurement - reverse to read
            total_counts[i] += count
            if bit == '1':
                bit_counts[i] += count
            i += 1
        i = 0

    final_bits = ''.join('1' if bit_counts[i] > total_counts[i] / 2 else '0' for i in range(num_bits))
    return final_bits

def encode_bstr(bitstr):
    """ returns QuantumCircuit w/ X gates applied  : |1> if bit is 1, else |0> """
    qc = QuantumCircuit(len(bitstr))
    i = 0
    for bit in bitstr:
        if bit == '1':
            qc.x(i)
        i += 1

    return qc


def build_pqc(qb_num, weights, num_layers=4):

    qc = QuantumCircuit(qb_num)
    num_params_per_layer = qb_num * 2

    p = ParameterVector('θ', len(weights))

    param_idx = 0
    for _ in range(num_layers):
        for i in range(qb_num):
            qc.ry(p[param_idx], i)
            param_idx += 1
            qc.rz(p[param_idx], i)
            param_idx += 1

        if qb_num > 1:
            for i in range(qb_num - 1):
                qc.cx(i, i + 1)

    return qc, p

def add_m(circuit):
    """measurements"""
    qb_num = circuit.num_qubits
    if circuit.num_clbits < qb_num:

      cr = ClassicalRegister(qb_num-circuit.num_clbits, 'c')
      circuit.add_register(cr)

    circuit.measure(range(qb_num), range(qb_num))
    return circuit

def calculate_cost(measured_outcomes, target_outputs):

    total_cost = 0
    num_data_points = len(measured_outcomes)

    for i in range(num_data_points):
        counts = measured_outcomes[i]
        target_output = target_outputs[i]

        predicted_output = majority_bstr(counts, len(target_output))

        if len(predicted_output) != len(target_output):
            if len(predicted_output) < len(target_output):
                predicted_output = '0' * (len(target_output) - len(predicted_output)) + predicted_output
            else:
                predicted_output = predicted_output[:len(target_output)]
            print(f"Warning: Predicted output length mismatch for data point {i}. Predicted: '{predicted_output}', Target: '{target_output}'. Adjusted prediction.")

        error_count = sum(b1 != b2 for b1, b2 in zip(predicted_output, target_output))
        data_point_cost = error_count / len(target_output) if target_output else 0

        total_cost += data_point_cost

    return total_cost / num_data_points if num_data_points > 0 else 0


def objective_function(weights, qb_num, num_layers, train_in, train_tar):

    measured_outcomes = []
    simulator = AerSimulator()

    for i in train_in:
        encoded_qc = encode_bstr(i)
        pqc_qc, params = build_pqc(qb_num, weights, num_layers=num_layers)
        param_bindings = {params[i]: weights[i] for i in range(len(weights))}
        pqc_bound = pqc_qc.assign_parameters(param_bindings)
        full_circuit = encoded_qc.compose(pqc_bound)
        # full_circuit_measured = full_circuit.copy()
        full_circuit_measured = add_m(full_circuit)

        shots = 15000 # can increase 
        job = simulator.run(full_circuit_measured, shots=shots)
        result = job.result()
        counts = result.get_counts(full_circuit_measured)
        measured_outcomes.append(counts)

    average_cost = calculate_cost(measured_outcomes, train_tar)
    print(f"Current Cost: {average_cost:.6f}")

    if average_cost <= 0.1:
        print("\n Low cost (< 0.1) - decoding :")
        i = 0
        for counts in measured_outcomes: # use enumareta in the future - works but could be cleaner
            bit_length = len(train_tar[i])
            predicted_bits = majority_bstr(counts, bit_length)
            predicted_bits = predicted_bits.zfill(bit_length)
            decoded_sample = b2_to_str(predicted_bits)

            print(f"  Input: '{b2_to_str(train_in[i])}', Predicted: '{decoded_sample}'")
            i+=1
    return average_cost


if __name__ == "__main__":
    main()
