#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <mpi.h>
#include <numeric>
#include <vector>

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);

  int processRank, processCount;
  MPI_Comm_rank(MPI_COMM_WORLD, &processRank);
  MPI_Comm_size(MPI_COMM_WORLD, &processCount);

  int vectorSize = 10000000;
  std::vector<int> vectorA, vectorB;

  if (processRank == 0) {
    if (vectorSize % processCount != 0) {
      vectorSize += processCount - (vectorSize % processCount);
    }
    vectorA.resize(vectorSize);
    vectorB.resize(vectorSize);
    std::srand(std::time(nullptr));
    for (int i = 0; i < vectorSize; ++i) {
      vectorA[i] = 1;
      vectorB[i] = 1;
    }
  }

  MPI_Bcast(&vectorSize, 1, MPI_INT, 0, MPI_COMM_WORLD);

  int localSize = vectorSize / processCount;
  std::vector<int> localVectorA(localSize), localVectorB(localSize);

  double startPar = MPI_Wtime();

  MPI_Scatter(vectorA.data(), localSize, MPI_INT, localVectorA.data(),
              localSize, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Scatter(vectorB.data(), localSize, MPI_INT, localVectorB.data(),
              localSize, MPI_INT, 0, MPI_COMM_WORLD);

  long long localDotProduct = 0;
  for (int i = 0; i < localSize; ++i) {
    localDotProduct += (long long)localVectorA[i] * localVectorB[i];
  }

  long long globalDotProduct;
  MPI_Reduce(&localDotProduct, &globalDotProduct, 1, MPI_LONG_LONG, MPI_SUM, 0,
             MPI_COMM_WORLD);

  double endPar = MPI_Wtime();
  double parallelTime = endPar - startPar;

  if (processRank == 0) {
    double startSeq = MPI_Wtime();
    long long seqDotProduct = 0;
    for (int i = 0; i < vectorSize; ++i) {
      seqDotProduct += (long long)vectorA[i] * vectorB[i];
    }
    double endSeq = MPI_Wtime();
    double seqTime = endSeq - startSeq;

    std::ofstream file("results_task2.csv", std::ios::app);
    if (file.is_open()) {
      file << processCount << "," << vectorSize << "," << parallelTime << ","
           << seqTime / parallelTime << "\n";
      file.close();
    }
    std::cout << "Procs: " << processCount << " Time: " << parallelTime 
              << " Result: " << globalDotProduct << std::endl;
  }

  MPI_Finalize();
  return 0;
}