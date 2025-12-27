#include <fstream>
#include <iostream>
#include <omp.h>
#include <vector>

using namespace std;

void writeToCSV(const string &filename, int threads, int num_vec, int vec_size,
                double total_time, double speedup) {
  ofstream file(filename, ios::app);
  if (file.is_open()) {
    file << threads << "," << num_vec << "," << vec_size << "," << total_time << "," << speedup
         << "\n";
    file.close();
  }
}

int main() {
  int n = 2000000;
  int num_vectors = 200;
  
  double seqTime = 0.0;

  ofstream file("task8_results.csv");
  file << "Threads,NumVectors,VecSize,Time,Speedup\n";
  file.close();

  cout << "Starting experiments..." << endl;

  for (int num_threads : {1, 2, 3, 4}) {
    omp_set_num_threads(num_threads);

    vector<vector<int>> vectors(num_vectors, vector<int>(n));
    vector<long long> scalar_products(num_vectors - 1, 0);

    double start_time = omp_get_wtime();

#pragma omp parallel sections
    {
#pragma omp section
      {
        for (int i = 0; i < num_vectors / 2; ++i) {
          for (int j = 0; j < n; ++j) {
            vectors[i][j] = j % 10;
          }
        }
      }

#pragma omp section
      {
        for (int i = num_vectors / 2; i < num_vectors; ++i) {
          for (int j = 0; j < n; ++j) {
            vectors[i][j] = j % 10;
          }
        }
      }
    }

#pragma omp parallel sections
    {
#pragma omp section
      {
        for (int i = 0; i < num_vectors / 2; ++i) {
          long long product = 0;
          for (int j = 0; j < n; ++j) {
            product += (long long)vectors[i][j] * vectors[i + 1][j];
          }
          scalar_products[i] = product;
        }
      }

#pragma omp section
      {
        for (int i = num_vectors / 2; i < num_vectors - 1; ++i) {
          long long product = 0;
          for (int j = 0; j < n; ++j) {
            product += (long long)vectors[i][j] * vectors[i + 1][j];
          }
          scalar_products[i] = product;
        }
      }
    }

    double end_time = omp_get_wtime();
    double total_time = end_time - start_time;

    if (num_threads == 1) {
      seqTime = total_time;
    }

    double speedup = seqTime / total_time;
    writeToCSV("task8_results.csv", num_threads, num_vectors, n, total_time, speedup);
    
    cout << "Threads: " << num_threads << " | Time: " << total_time << "s | Speedup: " << speedup << endl;
  }

  return 0;
}