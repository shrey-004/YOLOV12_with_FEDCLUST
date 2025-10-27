#!/bin/bash

echo "Starting server in background..."
python server.py &
server_pid=$!
sleep 5 # Wait for server to start

echo "Starting 6 clients in background..."
for i in {1..6}
do
    echo "Starting client $i"
    # Use CLIENT_ID environment variable to identify each client
    CLIENT_ID=$i python client.py &
done

# Wait for all background processes to finish
wait $server_pid