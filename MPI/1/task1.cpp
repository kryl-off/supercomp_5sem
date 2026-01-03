#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <mpi.h>
#include <vector>

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);

  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  int vectorSize = 10000000;
  std::vector<int> data;

  if (rank == 0) {
    if (vectorSize % size != 0) {
      vectorSize += size - (vectorSize % size);
    }
    data.resize(vectorSize);
    std::srand(std::time(nullptr));
    for (int i = 0; i < vectorSize; ++i) {
      data[i] = std::rand();
    }
  }

  MPI_Bcast(&vectorSize, 1, MPI_INT, 0, MPI_COMM_WORLD);

  int localSize = vectorSize / size;
  std::vector<int> localData(localSize);

  double startPar = MPI_Wtime();

  MPI_Scatter(data.data(), localSize, MPI_INT, localData.data(), localSize,
              MPI_INT, 0, MPI_COMM_WORLD);

  int localMin = *std::min_element(localData.begin(), localData.end());
  int localMax = *std::max_element(localData.begin(), localData.end());

  int globalMin, globalMax;
  MPI_Reduce(&localMin, &globalMin, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
  MPI_Reduce(&localMax, &globalMax, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

  double endPar = MPI_Wtime();
  double parallelTime = endPar - startPar;

  if (rank == 0) {
    double startSeq = MPI_Wtime();
    int seqMin = *std::min_element(data.begin(), data.end());
    int seqMax = *std::max_element(data.begin(), data.end());
    double endSeq = MPI_Wtime();
    double seqTime = endSeq - startSeq;

    std::ofstream file("results.csv", std::ios::app);
    if (file.is_open()) {
      file << size << "," << vectorSize << "," << parallelTime << ","
           << seqTime / parallelTime << "\n";
      file.close();
    }
    std::cout << "Procs: " << size << " Time: " << parallelTime << std::endl;
  }

  MPI_Finalize();
  return 0;
}