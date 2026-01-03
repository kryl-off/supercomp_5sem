#include <fstream>
#include <iostream>
#include <mpi.h>
#include <vector>

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);

  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  const int numExchanges = 1000;
  const std::vector<int> messageSizes = {
      1, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304};

  if (rank == 0) {
    std::ofstream file("results_task3.csv");
    file << "MessageSize,NumExchanges,TotalTime\n";
    file.close();
  }

  for (int msgSize : messageSizes) {
    std::vector<char> buffer(msgSize, 'a');

    MPI_Barrier(MPI_COMM_WORLD);
    double startTime = MPI_Wtime();

    for (int i = 0; i < numExchanges; ++i) {
      if (rank == 0) {
        MPI_Send(buffer.data(), msgSize, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
        MPI_Recv(buffer.data(), msgSize, MPI_CHAR, 1, 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
      } else {
        MPI_Recv(buffer.data(), msgSize, MPI_CHAR, 0, 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        MPI_Send(buffer.data(), msgSize, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
      }
    }

    double endTime = MPI_Wtime();
    double elapsed = endTime - startTime;

    if (rank == 0) {
      std::ofstream file("results_task3.csv", std::ios::app);
      if (file.is_open()) {
        file << msgSize << "," << numExchanges << "," << elapsed << "\n";
        file.close();
      }
      std::cout << "Size: " << msgSize << " bytes | Time: " << elapsed << "s"
                << std::endl;
    }
  }

  MPI_Finalize();
  return 0;
}