#include <fstream>
#include <iostream>
#include <omp.h>
#include <vector>
#include <algorithm>
#include <string>

using namespace std;

void multiplyBandMatrices(const vector<vector<int>> &A,
                          const vector<vector<int>> &B, vector<vector<int>> &C,
                          int n, int bandWidth) {
#pragma omp parallel for schedule(runtime)
  for (int i = 0; i < n; ++i) {
    for (int j = max(0, i - bandWidth); j < min(n, i + bandWidth + 1); ++j) {
      for (int k = max(0, i - bandWidth); k < min(n, i + bandWidth + 1); ++k) {
        C[i][j] += A[i][k] * B[k][j];
      }
    }
  }
}

void multiplyUpperTriangularMatrix(const vector<vector<int>> &A,
                                   const vector<vector<int>> &B,
                                   vector<vector<int>> &C, int n) {
#pragma omp parallel for schedule(runtime)
  for (int i = 0; i < n; ++i) {
    for (int j = i; j < n; ++j) {
      for (int k = 0; k < n; ++k) {
        C[i][j] += A[i][k] * B[k][j];
      }
    }
  }
}

vector<vector<int>> generateBandMatrix(int n, int bandWidth) {
  vector<vector<int>> mat(n, vector<int>(n, 0));
  for (int i = 0; i < n; ++i) {
    for (int j = max(0, i - bandWidth); j < min(n, i + bandWidth + 1); ++j) {
      mat[i][j] = rand() % 10 + 1;
    }
  }
  return mat;
}

vector<vector<int>> generateUpperTriangularMatrix(int n) {
  vector<vector<int>> mat(n, vector<int>(n, 0));
  for (int i = 0; i < n; ++i) {
    for (int j = i; j < n; ++j) {
      mat[i][j] = rand() % 10 + 1;
    }
  }
  return mat;
}

void saveResult(ofstream &file, string type, string sched, int threads, int n, double time, double speedup) {
    if (file.is_open()) {
        file << type << "," << sched << "," << threads << "," << n << "," << time << "," << speedup << "\n";
    }
}

int main() {
  int n = 1500;
  int bandWidth = 200;

  ofstream file("results_task5.csv");
  file << "MatrixType,Schedule,NumThreads,MatrixSize,Time,Speedup\n";
  file.close();

  vector<int> threadCounts = {1, 2, 4, 8};
  
  vector<omp_sched_t> schedTypes = {omp_sched_static, omp_sched_dynamic, omp_sched_guided};
  vector<string> schedNames = {"Static", "Dynamic", "Guided"};

  {
    vector<vector<int>> A = generateBandMatrix(n, bandWidth);
    vector<vector<int>> B = generateBandMatrix(n, bandWidth);
    vector<vector<int>> C(n, vector<int>(n, 0));
    
    omp_set_num_threads(1);
    omp_set_schedule(omp_sched_static, 0);
    double start = omp_get_wtime();
    multiplyBandMatrices(A, B, C, n, bandWidth);
    double seq_time = omp_get_wtime() - start;
    
    file.open("results_task5.csv", ios::app);
    saveResult(file, "Band", "Seq", 1, n, seq_time, 1.0); 

    for (int t : threadCounts) {
        if (t == 1) continue;
        omp_set_num_threads(t);
        for (size_t s = 0; s < schedTypes.size(); ++s) {
            omp_set_schedule(schedTypes[s], 10); 
            double s_par = omp_get_wtime();
            multiplyBandMatrices(A, B, C, n, bandWidth);
            double par_time = omp_get_wtime() - s_par;
            
            saveResult(file, "Band", schedNames[s], t, n, par_time, seq_time / par_time);
        }
    }
    file.close();
  }

  {
    vector<vector<int>> A = generateUpperTriangularMatrix(n);
    vector<vector<int>> B = generateUpperTriangularMatrix(n);
    vector<vector<int>> C(n, vector<int>(n, 0));

    omp_set_num_threads(1);
    omp_set_schedule(omp_sched_static, 0);
    double start = omp_get_wtime();
    multiplyUpperTriangularMatrix(A, B, C, n);
    double seq_time = omp_get_wtime() - start;

    file.open("results_task5.csv", ios::app);
    saveResult(file, "UpperTriangular", "Seq", 1, n, seq_time, 1.0);

    for (int t : threadCounts) {
        if (t == 1) continue;
        omp_set_num_threads(t);
        for (size_t s = 0; s < schedTypes.size(); ++s) {
            omp_set_schedule(schedTypes[s], 10);

            double s_par = omp_get_wtime();
            multiplyUpperTriangularMatrix(A, B, C, n);
            double par_time = omp_get_wtime() - s_par;

            saveResult(file, "UpperTriangular", schedNames[s], t, n, par_time, seq_time / par_time);
        }
    }
    file.close();
  }

  return 0;
}